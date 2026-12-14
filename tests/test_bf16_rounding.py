"""Pins the bf16 rounding behaviour measured for training-script review item 5 (CPU, synthetic, torch-only)."""
from __future__ import annotations

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class Bf16RoundingTests(unittest.TestCase):
    def test_merge_drops_a_delta_below_half_a_bf16_step(self):
        from scripts.lora_utils import LoRALinear
        from scripts.measure_bf16_rounding import merge_stats
        lin = torch.nn.Linear(1, 2, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            lin.weight.fill_(1.0)  # bf16 spacing at 1.0 is 2^-7, so half a step is 2^-8 (~0.0039)
        mod = LoRALinear(lin, r=1, alpha=1.0)
        with torch.no_grad():
            mod.lora_A.fill_(1.0)
            mod.lora_B.copy_(torch.tensor([[1e-3], [5e-3]]))
        merged = mod.merged_weight()
        self.assertEqual(merged.dtype, torch.bfloat16)
        self.assertEqual(merged[0, 0].item(), 1.0)              # 1e-3 is rounded away
        self.assertEqual(merged[1, 0].item(), 1.0 + 2 ** -7)    # 5e-3 rounds to one step
        delta = (mod.lora_B @ mod.lora_A).detach()
        self.assertEqual(merge_stats(lin.weight.detach(), delta, merged, n_inputs=4)["frac_delta_lost"], 0.5)

    def test_full_bf16_adamw_freezes_large_weights_fp32_does_not(self):
        w0 = torch.tensor([1.0, 0.02, 1e-3])
        p16 = torch.nn.Parameter(w0.to(torch.bfloat16))
        p32 = torch.nn.Parameter(w0.clone())
        kw = dict(lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        o16, o32 = torch.optim.AdamW([p16], **kw), torch.optim.AdamW([p32], **kw)
        for _ in range(10):
            p16.grad = torch.ones(3, dtype=torch.bfloat16)
            p32.grad = torch.ones(3)
            o16.step()
            o32.step()
        self.assertEqual(p16.detach()[:2].tolist(), w0.to(torch.bfloat16)[:2].tolist())  # never moved
        self.assertNotEqual(p16.detach()[2].item(), w0.to(torch.bfloat16)[2].item())
        self.assertTrue(bool((p32.detach() != w0).all()))

    def test_soup_below_half_rounds_a_one_step_move_away(self):
        sft = torch.full((4,), 0.02).to(torch.bfloat16)
        step = 2 ** -13  # bf16 spacing at 0.02
        grpo = (sft.float() + step).to(torch.bfloat16)
        self.assertEqual((grpo.float() - sft.float()).tolist(), [step] * 4)
        soup = (0.65 * sft.float() + 0.35 * grpo.float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(soup, sft))

    def test_measurement_is_deterministic_and_monotone(self):
        from scripts import measure_bf16_rounding as M
        kw = dict(shapes={"t": (32, 48)}, stds=(0.02,), ratios=(1e-3, 1e-2, 1e-1))
        a, b = M.part_a(**kw), M.part_a(**kw)
        self.assertEqual(a, b)
        lost = [r["frac_delta_lost"] for r in a]
        self.assertEqual(lost, sorted(lost, reverse=True))
        self.assertTrue(all("output_rel_err_lora_subspace" in r for r in a))


if __name__ == "__main__":
    unittest.main()
