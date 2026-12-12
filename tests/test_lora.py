"""Unit tests for pure-PyTorch LoRA utilities, gradient checkpointing, merging, and Soup interpolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestLoRAUtils(unittest.TestCase):
    def _make_toy_mlp(self, dtype=None) -> "nn.Module":
        if dtype is None:
            dtype = torch.bfloat16
        class ToyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32, bias=True, dtype=dtype)
                self.k_proj = nn.Linear(32, 16, bias=False, dtype=dtype)
                self.down_proj = nn.Linear(32, 32, bias=False, dtype=dtype)
                self.untouched = nn.Linear(32, 32, bias=False, dtype=dtype)

            def forward(self, x):
                return self.down_proj(self.q_proj(x)) + self.untouched(x)

        return ToyBlock()

    def test_zero_init_identity_and_disable_lora(self):
        from scripts.lora_utils import apply_lora, disable_lora, trainable_parameters

        torch.manual_seed(0)
        m = self._make_toy_mlp(dtype=torch.bfloat16)
        x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            base_out = m(x).clone()

        n_wrapped, n_train = apply_lora(m, r=8, alpha=16.0)
        self.assertEqual(n_wrapped, 3)  # q_proj, k_proj, down_proj
        self.assertGreater(n_train, 0)
        self.assertEqual(len(trainable_parameters(m)), 6)  # 3 * (A, B)

        # At initialization lora_B == 0 -> output equals base identically
        with torch.no_grad():
            init_out = m(x)
        self.assertTrue(torch.equal(base_out, init_out))

        # Perturb lora_B -> output diverges, and disable_lora restores exact base_out
        with torch.no_grad():
            m.q_proj.lora_B.fill_(0.05)
            changed_out = m(x)
            self.assertFalse(torch.allclose(base_out, changed_out))
            with disable_lora(m):
                ref_out = m(x)
            self.assertTrue(torch.equal(base_out, ref_out))

    def test_merge_inplace_parity(self):
        from scripts.lora_utils import LoRALinear, apply_lora, merge_lora_inplace

        torch.manual_seed(1)
        m = self._make_toy_mlp(dtype=torch.bfloat16)
        apply_lora(m, r=8, alpha=16.0)
        with torch.no_grad():
            m.q_proj.lora_B.normal_(0, 0.05)
            m.down_proj.lora_B.normal_(0, 0.05)
        x = torch.randn(3, 4, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            lora_out = m(x)

        n_merged = merge_lora_inplace(m)
        self.assertEqual(n_merged, 3)
        self.assertFalse(any(isinstance(mod, LoRALinear) for mod in m.modules()))
        with torch.no_grad():
            merged_out = m(x)
        self.assertLess((lora_out.float() - merged_out.float()).abs().max().item(), 2e-2)

    @unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed")
    def test_qwen2_grad_ckpt_and_save_merged_pretrained(self):
        from scripts.colab_phase2_sft import load_base_model
        from scripts.colab_soup_sweep import interpolate_into
        from scripts.lora_utils import (
            apply_lora,
            disable_lora,
            enable_grad_checkpointing,
            save_merged_pretrained,
            trainable_parameters,
        )

        for tie in (True, False):
            torch.manual_seed(42)
            cfg = Qwen2Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=tie,
            )
            model = Qwen2ForCausalLM(cfg).to(torch.bfloat16)
            input_ids = torch.randint(0, 128, (2, 10))
            labels = input_ids.clone()
            with torch.no_grad():
                base_logits = model(input_ids=input_ids).logits.clone()

            n_wrapped, _ = apply_lora(model, r=4, alpha=8.0)
            self.assertEqual(n_wrapped, 14)  # 2 layers * 7 linear projections

            # Verify gradient checkpointing produces non-zero grads on all LoRA params
            model.config.use_cache = False
            enable_grad_checkpointing(model)
            model.train()
            out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()

            opt_params = trainable_parameters(model)
            self.assertEqual(len(opt_params), 28)
            for p in opt_params:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())
            # Update LoRA weights slightly
            with torch.no_grad():
                for p in opt_params:
                    p.add_(-0.1 * p.grad)

            model.eval()
            with torch.no_grad():
                lora_logits = model(input_ids=input_ids).logits
                with disable_lora(model):
                    ref_logits = model(input_ids=input_ids).logits
            self.assertTrue(torch.equal(base_logits, ref_logits))

            # Non-destructive merged save & standard HF reload parity
            with tempfile.TemporaryDirectory() as td:
                save_dir = Path(td) / "merged"
                save_merged_pretrained(model, save_dir)
                reloaded = load_base_model(str(save_dir), torch.bfloat16)
                reloaded.eval()
                with torch.no_grad():
                    reloaded_logits = reloaded(input_ids=input_ids).logits
                self.assertLess((lora_logits.float() - reloaded_logits.float()).abs().max().item(), 5e-2)

                # Verify in-place Soup interpolation
                sd_sft = {k: v.detach().cpu().clone() for k, v in reloaded.state_dict().items()}
                sd_grpo = {k: (v * 0.5).detach().cpu().clone() for k, v in sd_sft.items()}
                interpolate_into(reloaded, sd_sft, sd_grpo, alpha=0.5, dtype=torch.bfloat16)
                expected_w = (0.75 * sd_sft["model.layers.0.self_attn.q_proj.weight"].float()).to(torch.bfloat16)
                self.assertTrue(
                    torch.equal(reloaded.state_dict()["model.layers.0.self_attn.q_proj.weight"].cpu(), expected_w)
                )


if __name__ == "__main__":
    unittest.main()
