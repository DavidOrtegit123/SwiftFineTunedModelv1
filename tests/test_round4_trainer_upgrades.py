"""Round 4 trainer upgrades (docs/ROUND4_TRAINER_BRIEF.md): precision fixes, SFT mask check, GRPO/DAPO controls.

Offline and CPU-only: no GPU, training run, download or Swift execution. Torch tests are skipped without torch;
the small Qwen2 save/load tests also need transformers. Run with the temporary overlay:
    uv run --offline --with torch --with transformers python -m unittest tests.test_round4_trainer_upgrades
"""
from __future__ import annotations

import copy
import io
import json
import math
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import train_state as T

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

REPO = Path(__file__).resolve().parents[1]


def adam_pair(shape, *, std, lr, snr, steps, seed, ones=False, wd=0.01):
    """KahanAdamW on bf16 weights (bf16 gradients), fp32 AdamW on the same start (fp32 gradients), and the
    historical bf16 AdamW. Returns the three parameters, the Kahan optimizer and the start weights."""
    from scripts.bf16_optim import KahanAdamW

    g = torch.Generator().manual_seed(seed)
    w0 = (torch.ones(shape) if ones else torch.randn(shape, generator=g) * std).to(torch.bfloat16)
    pk, pb = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    p32 = torch.nn.Parameter(w0.float().clone())
    kw = dict(lr=lr, betas=(0.9, 0.95), weight_decay=wd)
    ok, o32, ob = KahanAdamW([pk], **kw), torch.optim.AdamW([p32], **kw), torch.optim.AdamW([pb], **kw)
    mu = torch.ones(shape) * snr if ones else torch.randn(shape, generator=g) * snr
    for _ in range(steps):
        grad = mu + torch.randn(shape, generator=g)
        pk.grad, pb.grad, p32.grad = grad.to(torch.bfloat16), grad.to(torch.bfloat16), grad.clone()
        ok.step()
        o32.step()
        ob.step()
    return pk, ok, p32, pb, w0


def update_stats(w, w0, ref):
    u = w.double() - w0.double()
    u32 = ref.detach().double() - w0.double()
    return {"moved": (u != 0).double().mean().item(),
            "cos": torch.nn.functional.cosine_similarity(u.flatten(), u32.flatten(), dim=0).item(),
            "ratio": (u.norm() / u32.norm()).item()}


class TinyLM(torch.nn.Module if HAS_TORCH else object):
    """Embedding + linear head; returns an object with `.logits` like a Hugging Face causal LM."""

    def __init__(self, vocab=13, dim=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab, dim)
        self.norm_w = torch.nn.Parameter(torch.ones(dim))
        self.head = torch.nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.head(torch.tanh(self.emb(input_ids)) * self.norm_w))


# ---------------------------------------------------------------- Part A: Kahan-compensated bf16 AdamW

@unittest.skipUnless(HAS_TORCH, "torch not installed")
class KahanAdamWAccuracyTests(unittest.TestCase):
    def test_gaussian_weights_match_fp32_adamw_where_bf16_adamw_fails(self):
        for snr in (0.1, 1.0):
            pk, ok, p32, pb, w0 = adam_pair((512, 512), std=0.02, lr=1e-5, snr=snr, steps=100, seed=7)
            master = update_stats(ok.master_weight(pk), w0, p32)
            self.assertEqual(master["moved"], 1.0, snr)
            self.assertGreater(master["cos"], 0.99, snr)
            self.assertTrue(0.95 <= master["ratio"] <= 1.05, (snr, master))
            big = w0.abs() >= 2 ** -8
            self.assertTrue(bool((ok.master_weight(pk)[big] != w0[big].float()).all()), "every |w| >= 2^-8 moves")
            pure = update_stats(pb.detach(), w0, p32)
            self.assertLess(pure["moved"], 0.5)  # the v3 swamping this fixes
            self.assertLess(pure["ratio"], 0.5)

    def test_rmsnorm_weights_at_one_move(self):
        pk, ok, p32, pb, w0 = adam_pair((896,), std=0.0, lr=1e-5, snr=1.0, steps=100, seed=9, ones=True)
        master = update_stats(ok.master_weight(pk), w0, p32)
        self.assertEqual(master["moved"], 1.0)
        self.assertGreater(master["cos"], 0.99)
        self.assertTrue(0.95 <= master["ratio"] <= 1.05, master)
        self.assertTrue(bool((pb.detach() == 1).all()), "bf16 AdamW never moves RMSNorm weights at 1.0")
        # After enough steps the accumulated move also reaches the bf16 weights used in the forward pass.
        pk4, ok4, p32_4, pb4, _ = adam_pair((896,), std=0.0, lr=1e-5, snr=1.0, steps=400, seed=9, ones=True)
        self.assertTrue(bool((pk4.detach() != 1).all()))
        self.assertTrue(bool((pb4.detach() == 1).all()))

    def test_small_updates_are_not_lost_over_long_runs(self):
        # A bf16 compensation buffer kept only 35-45% of the update norm here; the int16 residual is exact.
        for lr in (1e-6, 3e-6):
            pk, ok, p32, _, w0 = adam_pair((896,), std=0.0, lr=lr, snr=1.0, steps=1000, seed=9, ones=True)
            st = update_stats(ok.master_weight(pk), w0, p32)
            self.assertTrue(0.99 <= st["ratio"] <= 1.01, (lr, st))
            self.assertGreater(st["cos"], 0.999)

    def test_bf16_weight_is_nearest_value_of_master(self):
        pk, ok, *_ = adam_pair((256, 64), std=0.02, lr=1e-4, snr=1.0, steps=20, seed=3)
        master = ok.master_weight(pk)
        nearest = master.to(torch.bfloat16)
        ties = (master.view(torch.int32) & 0xFFFF) == 0x8000
        self.assertTrue(bool(((pk.detach() == nearest) | ties).all()))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class KahanAdamWFormulaTests(unittest.TestCase):
    def test_fp32_parameters_match_torch_adamw(self):
        from scripts.bf16_optim import KahanAdamW

        g = torch.Generator().manual_seed(1)
        w = torch.randn(64, 32, generator=g)
        a, b = torch.nn.Parameter(w.clone()), torch.nn.Parameter(w.clone())
        kw = dict(lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        oa, ob = KahanAdamW([a], **kw), torch.optim.AdamW([b], foreach=False, **kw)
        for _ in range(20):
            grad = torch.randn(64, 32, generator=g)
            a.grad, b.grad = grad.clone(), grad.clone()
            oa.step()
            ob.step()
        self.assertNotIn("master_lo", oa.state[a])
        self.assertTrue(torch.allclose(a, b, rtol=1e-6, atol=1e-8))

    def test_decoupled_weight_decay_applies_to_the_master_weight(self):
        from scripts.bf16_optim import KahanAdamW

        p = torch.nn.Parameter(torch.ones(100, dtype=torch.bfloat16))
        ref = torch.nn.Parameter(torch.ones(100))
        o, oref = KahanAdamW([p], lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95)), \
            torch.optim.AdamW([ref], lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95))
        for _ in range(50):
            p.grad, ref.grad = torch.zeros_like(p), torch.zeros_like(ref)
            o.step()
            oref.step()
        expect = (1 - 1e-2 * 0.1) ** 50
        self.assertTrue(torch.allclose(o.master_weight(p), torch.full((100,), expect), rtol=1e-6))
        self.assertTrue(torch.allclose(o.master_weight(p), ref.detach(), rtol=1e-6))

    def test_chunking_is_bit_identical(self):
        from scripts.bf16_optim import KahanAdamW

        outs = []
        for chunk in (1 << 24, 1000):
            g = torch.Generator().manual_seed(5)
            p = torch.nn.Parameter((torch.randn(97, 61, generator=g) * 0.02).to(torch.bfloat16))
            o = KahanAdamW([p], lr=1e-5, betas=(0.9, 0.95), chunk_numel=chunk)
            for _ in range(5):
                p.grad = torch.randn(97, 61, generator=g).to(torch.bfloat16)
                o.step()
            outs.append((p.detach().clone(), o.state[p]["master_lo"].clone(), o.state[p]["exp_avg_sq"].clone()))
        for x, y in zip(*outs):
            self.assertTrue(torch.equal(x, y))

    def test_guards(self):
        from scripts.bf16_optim import KahanAdamW

        with self.assertRaises(ValueError):
            KahanAdamW([torch.nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))], betas=(0.9, 0.999))
        with self.assertRaises(ValueError):
            KahanAdamW([torch.nn.Parameter(torch.zeros(3, dtype=torch.float16))], betas=(0.9, 0.95))
        KahanAdamW([torch.nn.Parameter(torch.zeros(3))], betas=(0.9, 0.999))  # fp32 moments are fine

    def test_split_and_join_are_exact_inverses(self):
        from scripts.bf16_optim import join_master, split_master

        g = torch.Generator().manual_seed(0)
        bits = torch.randint(-2 ** 31, 2 ** 31 - 1, (200_000,), generator=g, dtype=torch.int64).to(torch.int32)
        x = bits.view(torch.float32)
        edge = torch.tensor([0.0, -0.0, 1.0, -1.0, 1e-40, -1e-40, 2 ** -8, 3.0e38, 0.02, -0.02])
        x = torch.cat([x[torch.isfinite(x)], edge])
        hi, lo = split_master(x)
        self.assertEqual(hi.dtype, torch.int16)
        self.assertEqual(lo.dtype, torch.int16)
        back = join_master(hi.view(torch.bfloat16), lo)
        self.assertTrue(torch.equal(back.view(torch.int32), x.view(torch.int32)))
        # Non-contiguous bf16 views must also round-trip cleanly.
        mat = x[:12].reshape(3, 4)
        hi_m, lo_m = split_master(mat)
        back_t = join_master(hi_m.view(torch.bfloat16).t(), lo_m.t())
        self.assertTrue(torch.equal(back_t.view(torch.int32), mat.t().contiguous().view(torch.int32)))
        p = hi.view(torch.bfloat16).float()
        ok = torch.isfinite(p)
        err = (p[ok].double() - x[ok].double()).abs()
        rne = (x[ok].to(torch.bfloat16).double() - x[ok].double()).abs()
        self.assertTrue(bool((err <= rne).all()), "the bf16 half is a nearest value")


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class KahanAdamWResumeTests(unittest.TestCase):
    def setup(self, seed):
        from scripts.bf16_optim import KahanAdamW

        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4))
        model.to(torch.bfloat16)
        with torch.no_grad():
            model[0].bias.fill_(1.0)  # RMSNorm-like magnitude: most of each update goes to the residual
        opt = KahanAdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
        return model, opt, sch

    def step(self, model, opt, sch, i):
        g = torch.Generator().manual_seed(100 + i)
        x, y = torch.randn(8, 16, generator=g).to(torch.bfloat16), torch.randint(0, 4, (8,), generator=g)
        torch.nn.functional.cross_entropy(model(x).float(), y).backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)

    def test_mid_run_resume_is_bit_exact(self):
        m1, o1, s1 = self.setup(0)
        for i in range(6):
            self.step(m1, o1, s1, i)
        m2, o2, s2 = self.setup(0)
        for i in range(3):
            self.step(m2, o2, s2, i)
        self.assertTrue(any(bool(st["master_lo"].ne(0).any()) for st in o2.state.values()))
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "state"
            T.save_train_state(dst, tensors={"trainable": T.trainable_state(m2), "optimizer": o2.state_dict(),
                                             "scheduler": s2.state_dict()},
                               meta={"fingerprint": "f", "step": 3}, saver=T.torch_saver)
            m3, o3, s3 = self.setup(99)  # different init, as after a restart
            tensors, _ = T.load_train_state(dst, expected_fingerprint="f", loader=T.torch_loader)
            T.restore_trainable(m3, tensors["trainable"])
            o3.load_state_dict(tensors["optimizer"])
            s3.load_state_dict(tensors["scheduler"])
        for st in o3.state.values():
            self.assertEqual(st["step"].dtype, torch.float32)
            self.assertEqual(st["master_lo"].dtype, torch.int16)
            self.assertEqual(st["exp_avg"].dtype, torch.bfloat16)
        for i in range(3, 6):
            self.step(m3, o3, s3, i)
        for a, b in zip(m1.parameters(), m3.parameters()):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(o1.state[a]["master_lo"], o3.state[b]["master_lo"]))
            self.assertTrue(torch.equal(o1.state[a]["exp_avg_sq"], o3.state[b]["exp_avg_sq"]))


# ---------------------------------------------------------------- Part A: precision choice, fp32 master, saving

@unittest.skipUnless(HAS_TORCH, "torch not installed")
class PrecisionTests(unittest.TestCase):
    def test_resolve_precision(self):
        from scripts.bf16_optim import resolve_precision as R

        self.assertEqual(R("auto", lora=False, n_params=494_000_000, vram_gb=22.5), "fp32_master_bf16")
        self.assertEqual(R("auto", lora=False, n_params=1_544_000_000, vram_gb=22.5), "bf16_kahan")
        self.assertEqual(R("auto", lora=False, n_params=1_544_000_000, vram_gb=39.6), "fp32_master_bf16")
        self.assertEqual(R("bf16_pure", lora=False, n_params=494_000_000, vram_gb=22.5), "bf16_pure")
        self.assertEqual(R("bf16_kahan", lora=False, n_params=494_000_000, vram_gb=80), "bf16_kahan")
        self.assertEqual(R("auto", lora=True, n_params=3_000_000_000, vram_gb=22.5), "bf16_pure")
        with self.assertRaises(ValueError):
            R("bf16_kahan", lora=True, n_params=1, vram_gb=22.5)
        with self.assertRaises(ValueError):
            R("auto", lora=False, n_params=1, vram_gb=15, bf16_ok=False)
        self.assertEqual(R("bf16_pure", lora=False, n_params=1, vram_gb=15, bf16_ok=False), "bf16_pure")
        with self.assertRaises(ValueError):
            R("fp16", lora=False, n_params=1, vram_gb=22.5)

    def test_helpers(self):
        from scripts.bf16_optim import KahanAdamW, autocast_factory, load_dtype_for, make_optimizer, \
            train_dtype, want_fp32_weights

        self.assertEqual(train_dtype("fp32_master_bf16", torch.bfloat16), torch.float32)
        self.assertEqual(train_dtype("bf16_kahan", torch.bfloat16), torch.bfloat16)
        self.assertEqual(load_dtype_for("auto", lora=False, low_dtype=torch.bfloat16), torch.float32)
        self.assertEqual(load_dtype_for("bf16_kahan", lora=False, low_dtype=torch.bfloat16), torch.bfloat16)
        self.assertEqual(load_dtype_for("auto", lora=True, low_dtype=torch.bfloat16), torch.bfloat16)
        self.assertTrue(want_fp32_weights("auto", "fp32_master_bf16"))
        self.assertFalse(want_fp32_weights("auto", "bf16_kahan"))
        self.assertTrue(want_fp32_weights("always", "bf16_kahan"))
        self.assertFalse(want_fp32_weights("always", "bf16_pure"))
        self.assertFalse(want_fp32_weights("never", "fp32_master_bf16"))
        p = [torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))]
        self.assertIsInstance(make_optimizer("bf16_kahan", p, lr=1e-5), KahanAdamW)
        self.assertIs(type(make_optimizer("bf16_pure", p, lr=1e-5)), torch.optim.AdamW)
        lin = torch.nn.Linear(4, 4)
        with autocast_factory("fp32_master_bf16", "cpu")():
            self.assertEqual(lin(torch.randn(2, 4)).dtype, torch.bfloat16)
        with autocast_factory("bf16_kahan", "cpu")():
            self.assertEqual(lin(torch.randn(2, 4)).dtype, torch.float32)

    def test_fp32_master_step_under_autocast_applies_small_updates(self):
        from scripts.bf16_optim import autocast_factory, make_optimizer

        amp = autocast_factory("fp32_master_bf16", "cpu")
        m32 = TinyLM(seed=1)
        m16 = copy.deepcopy(m32).to(torch.bfloat16)
        o32 = make_optimizer("fp32_master_bf16", list(m32.parameters()), lr=1e-5)
        o16 = make_optimizer("bf16_pure", list(m16.parameters()), lr=1e-5)
        ids = torch.randint(0, 13, (2, 6), generator=torch.Generator().manual_seed(0))
        for model, opt, ctx in ((m32, o32, amp), (m16, o16, None)):
            for _ in range(5):
                if ctx is not None:
                    with ctx():
                        logits = model(ids).logits
                    self.assertEqual(logits.dtype, torch.bfloat16)
                else:
                    logits = model(ids).logits
                loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), ids.flatten())
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
        self.assertEqual(m32.norm_w.dtype, torch.float32)
        self.assertTrue(bool((m32.norm_w != 1).all()), "fp32 master RMSNorm-like weights move at lr 1e-5")
        self.assertTrue(bool((m16.norm_w == 1).all()), "bf16 AdamW leaves them at 1.0")

    def test_fp32_master_state_and_shared_low_precision_state_dict(self):
        from scripts.bf16_optim import KahanAdamW, fp32_master_state, join_master, low_precision_state_dict

        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(5, 3)
                self.out = torch.nn.Linear(3, 5, bias=False)
                self.out.weight = self.emb.weight

        m = Tied()
        sd = low_precision_state_dict(m)
        self.assertEqual(sd["emb.weight"].dtype, torch.bfloat16)
        self.assertEqual(sd["emb.weight"].data_ptr(), sd["out.weight"].data_ptr())
        self.assertEqual(list(fp32_master_state(m)), ["emb.weight"])  # a tied weight is listed once
        m16 = Tied().to(torch.bfloat16)
        opt = KahanAdamW(m16.parameters(), lr=1e-3, betas=(0.9, 0.95))
        m16.emb.weight.grad = torch.randn(5, 3).to(torch.bfloat16)
        opt.step()
        st = fp32_master_state(m16, opt)
        self.assertEqual(st["emb.weight"].dtype, torch.float32)
        self.assertTrue(torch.equal(st["emb.weight"], join_master(m16.emb.weight.detach(),
                                                                  opt.state[m16.emb.weight]["master_lo"])))

    def test_cast_parameters_keeps_buffers_and_ties(self):
        from scripts.bf16_optim import cast_parameters_

        m = TinyLM()
        m.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32), persistent=False)
        m.head.weight = torch.nn.Parameter(m.head.weight.detach().clone())
        cast_parameters_(m, torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in m.parameters()))
        self.assertEqual(m.inv_freq.dtype, torch.float32)


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "torch and transformers not installed")
class Bf16CheckpointTests(unittest.TestCase):
    def tiny(self, tie):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tie)
        return Qwen2ForCausalLM(cfg)

    def test_fp32_master_model_saves_a_bf16_checkpoint(self):
        from safetensors import safe_open

        from scripts.bf16_optim import FP32_WEIGHTS_FILE, fp32_master_state, save_bf16_pretrained, save_fp32_weights
        from scripts.colab_phase2_sft import load_base_model

        for tie in (True, False):
            model = self.tiny(tie)  # fp32
            with torch.no_grad():
                model.model.norm.weight.add_(1e-4)  # not representable in bf16
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                save_bf16_pretrained(model, out)
                save_fp32_weights(fp32_master_state(model), out / FP32_WEIGHTS_FILE, precision="fp32_master_bf16")
                self.assertEqual(model.model.norm.weight.dtype, torch.float32, "live weights untouched")
                cfg = json.loads((out / "config.json").read_text())
                self.assertEqual(cfg.get("torch_dtype", cfg.get("dtype")), "bfloat16")
                with safe_open(str(out / "model.safetensors"), "pt") as f:
                    keys = set(f.keys())
                    self.assertEqual({f.get_tensor(k).dtype for k in keys}, {torch.bfloat16})
                self.assertEqual("lm_head.weight" in keys, not tie)
                loaded = load_base_model(str(out), torch.bfloat16)
                for (n, a), (_, b) in zip(model.named_parameters(), loaded.named_parameters()):
                    self.assertTrue(torch.equal(a.detach().to(torch.bfloat16), b.detach()), n)
                with safe_open(str(out / FP32_WEIGHTS_FILE), "pt") as f:
                    self.assertEqual(f.metadata()["precision"], "fp32_master_bf16")
                    self.assertTrue(torch.equal(f.get_tensor("model.norm.weight"), model.model.norm.weight.detach()))

    def test_bf16_model_saves_exactly_as_before(self):
        from scripts.bf16_optim import save_bf16_pretrained

        model = self.tiny(True).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            save_bf16_pretrained(model, a)
            model.save_pretrained(b)
            self.assertEqual((a / "model.safetensors").read_bytes(), (b / "model.safetensors").read_bytes())
            self.assertEqual((a / "config.json").read_text(), (b / "config.json").read_text())


# ---------------------------------------------------------------- resume fingerprints

class FingerprintTests(unittest.TestCase):
    def test_new_controls_and_precision_are_in_the_resume_fingerprint(self):
        import ast

        def run_fp_args(rel):
            tree = ast.parse((REPO / rel).read_text())
            for node in tree.body:
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RUN_FP_ARGS":
                    return set(ast.literal_eval(node.value))
            raise AssertionError(f"RUN_FP_ARGS missing in {rel}")

        grpo = run_fp_args("scripts/colab_phase3_grpo.py")
        for k in ("kl_guard_mode", "logprob_temp", "loss_agg", "clip_eps_high", "advantage_norm",
                  "max_zero_var_retries", "clip_eps", "max_kl", "temp", "seed"):
            self.assertIn(k, grpo)
        self.assertIn("loss_weighting", run_fp_args("scripts/colab_phase2_sft.py"))
        for rel in ("scripts/colab_phase2_sft.py", "scripts/colab_phase3_grpo.py"):
            src = (REPO / rel).read_text()
            self.assertIn('"precision": precision,', src, rel)
            self.assertIn("for k in RUN_FP_ARGS", src, rel)

    def test_state_from_another_precision_is_refused(self):
        def fp(precision):
            return T.fingerprint({"kind": "grpo", "precision": precision, "lr": 1e-5})

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "state"
            T.save_train_state(dst, tensors={"x": 1}, meta={"fingerprint": fp("bf16_pure"), "step": 1},
                               saver=lambda o, p: p.write_text(json.dumps(o)))
            with self.assertRaises(T.ResumeMismatch):
                T.load_train_state(dst, expected_fingerprint=fp("fp32_master_bf16"),
                                   loader=lambda p: json.loads(p.read_text()))
            self.assertIsNotNone(T.load_train_state(dst, expected_fingerprint=fp("bf16_pure"),
                                                    loader=lambda p: json.loads(p.read_text())))


# ---------------------------------------------------------------- Part B: SFT mask prefix

class FakeTokenizer:
    """Characters as token ids. With `bad_index`, the prompt of that example gains a trailing token the full
    conversation lacks (as a boundary merge would)."""

    def __init__(self, bad_index=None):
        self.bad_index, self.calls = bad_index, 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        ids = [ord(c) for c in text]
        example = self.calls // 2
        if self.calls % 2 == 0 and example == self.bad_index:
            ids.append(9999)
        self.calls += 1
        return {"input_ids": ids}


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class SftPrefixTests(unittest.TestCase):
    rows = [{"system": "s", "user": f"question {i}", "assistant": "func f() -> Int { 1 }"} for i in range(3)]

    def test_matching_prefix_masks_the_prompt(self):
        from scripts.colab_phase2_sft import tokenize_sft_examples

        data = tokenize_sft_examples(self.rows, FakeTokenizer())
        self.assertEqual(len(data), 3)
        ids, labels = data[0]
        n_prompt = len("<system>s<user>question 0<assistant>")
        self.assertEqual(labels[:n_prompt], [-100] * n_prompt)
        self.assertEqual(labels[n_prompt:], ids[n_prompt:])

    def test_prefix_mismatch_fails_closed(self):
        from scripts.colab_phase2_sft import tokenize_sft_examples

        with self.assertRaises(ValueError) as cm:
            tokenize_sft_examples(self.rows, FakeTokenizer(bad_index=1))
        msg = str(cm.exception)
        self.assertIn("SFT example 1", msg)
        n_prompt = len("<system>s<user>question 1<assistant>") + 1
        n_full = len("<system>s<user>question 1<assistant>func f() -> Int { 1 }")
        self.assertIn(f"{n_prompt} prompt tokens", msg)
        self.assertIn(f"{n_full} full", msg)


# ---------------------------------------------------------------- Part B: GRPO controls

@unittest.skipUnless(HAS_TORCH, "torch not installed")
class LogprobTemperatureTests(unittest.TestCase):
    def test_tempered_and_unit_logprobs(self):
        from scripts.colab_phase3_grpo import logprob_temperature, sequence_token_logprobs

        logits = torch.randn(1, 6, 13, generator=torch.Generator().manual_seed(2))
        model = lambda input_ids, attention_mask: SimpleNamespace(logits=logits)  # noqa: E731
        seq = torch.tensor([[1, 2, 3, 4, 5, 6]])
        for t in (1.0, 0.8):
            got = sequence_token_logprobs(model, seq, 2, temperature=t)
            want = torch.log_softmax(logits[0, 1:-1] / t, dim=-1).gather(-1, seq[0, 2:, None]).squeeze(-1)
            self.assertTrue(torch.allclose(got, want, atol=1e-6))
        self.assertFalse(torch.allclose(sequence_token_logprobs(model, seq, 2, temperature=0.8),
                                        sequence_token_logprobs(model, seq, 2)))
        self.assertEqual(logprob_temperature("unit", 0.8), 1.0)
        self.assertEqual(logprob_temperature("sampling", 0.8), 0.8)
        self.assertEqual(logprob_temperature("sampling", 0.0), 1.0)
        with self.assertRaises(ValueError):
            logprob_temperature("greedy", 0.8)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class LossTermsTests(unittest.TestCase):
    def test_sequence_and_token_aggregation_hand_computed(self):
        from scripts.colab_phase3_grpo import reduce_sequence_loss

        a, b = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0])
        seq = sum(float(reduce_sequence_loss(x, loss_agg="sequence", n_act=2, total_tokens=4)) for x in (a, b))
        tok = sum(float(reduce_sequence_loss(x, loss_agg="token", n_act=2, total_tokens=4)) for x in (a, b))
        self.assertAlmostEqual(seq, (2.0 + 4.0) / 2)        # mean of per-sequence means
        self.assertAlmostEqual(tok, (1 + 2 + 3 + 4) / 4.0)  # mean over all tokens
        with self.assertRaises(ValueError):
            reduce_sequence_loss(a, loss_agg="batch", n_act=2, total_tokens=4)

    def test_asymmetric_clip(self):
        from scripts.colab_phase3_grpo import grpo_token_terms

        old = torch.zeros(2)
        new = torch.tensor([math.log(1.25), math.log(0.7)], requires_grad=True)
        for adv, high, want0 in ((1.0, 0.2, -1.2), (1.0, 0.28, -1.25)):
            per_tok, _, _ = grpo_token_terms(new, old, old, adv, clip_low=0.2, clip_high=high, kl_beta=0.0)
            self.assertAlmostEqual(float(per_tok[0].detach()), want0, places=5)
        per_tok, _, _ = grpo_token_terms(new, old, old, -1.0, clip_low=0.2, clip_high=0.28, kl_beta=0.0)
        self.assertAlmostEqual(float(per_tok[1].detach()), 0.8, places=5)  # ratio 0.7 < 1 - 0.2 for a negative advantage
        # Clip-higher keeps the gradient of a positive-advantage token at ratio 1.25, which the symmetric clip zeroes.
        for high, nonzero in ((0.2, False), (0.28, True)):
            new.grad = None
            per_tok, _, _ = grpo_token_terms(new, old, old, 1.0, clip_low=0.2, clip_high=high, kl_beta=0.0)
            per_tok[0].backward()
            self.assertEqual(bool(new.grad[0] != 0), nonzero)

    def test_kl_terms(self):
        from scripts.colab_phase3_grpo import grpo_token_terms

        new = torch.zeros(3)
        ref = torch.tensor([0.0, -1.0, 1.0])
        per_tok, kl, step_kl = grpo_token_terms(new, new.clone(), ref, 0.0, clip_low=0.2, clip_high=0.2, kl_beta=0.5)
        want = torch.exp(ref) - ref - 1
        self.assertTrue(torch.allclose(kl, want))
        self.assertTrue(torch.allclose(per_tok, 0.5 * want))
        self.assertTrue(torch.equal(step_kl, torch.zeros(3)))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class AdvantageTests(unittest.TestCase):
    def test_std_matches_v3_and_mean_only_skips_std(self):
        from scripts.colab_phase3_grpo import group_advantages

        rewards = [1.0, 0.0, 0.0, 0.0] + [0.15] * 4 + [-0.25, 1.0, 0.15, -0.05]
        adv, active = group_advantages(rewards, 4, "std")
        self.assertEqual(active, 2)
        sd = math.sqrt(0.1875)
        self.assertAlmostEqual(adv[0], 0.75 / (sd + 1e-6))
        self.assertAlmostEqual(adv[1], -0.25 / (sd + 1e-6))
        self.assertEqual(adv[4:8], [0.0] * 4)
        mo, active_mo = group_advantages(rewards, 4, "mean_only")
        self.assertEqual(active_mo, 2)
        self.assertEqual(mo[:4], [0.75, -0.25, -0.25, -0.25])
        self.assertEqual(mo[4:8], [0.0] * 4)
        mu = sum(rewards[8:]) / 4
        self.assertEqual(mo[8:], [x - mu for x in rewards[8:]])
        with self.assertRaises(ValueError):
            group_advantages(rewards, 4, "rank")

    def test_std_mode_is_the_v3_formula(self):
        import random

        from scripts.colab_phase3_grpo import group_advantages

        rng = random.Random(0)
        G, P = 8, 5
        rewards = [rng.choice([-0.25, -0.15, -0.05, 0.0, 0.15, 1.0]) for _ in range(G * P)]
        v3 = []
        for g_idx in range(P):  # verbatim v3 loop
            grp_r = rewards[g_idx * G:(g_idx + 1) * G]
            mu = sum(grp_r) / len(grp_r)
            std = math.sqrt(sum((x - mu) ** 2 for x in grp_r) / len(grp_r))
            v3.extend([0.0] * G if std < 1e-5 else [max(-3.0, min(3.0, (x - mu) / (std + 1e-6))) for x in grp_r])
        self.assertEqual(group_advantages(rewards, G, "std")[0], v3)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class ZeroVarianceRefillTests(unittest.TestCase):
    def make(self, pool, rewards, tag):
        return {"prob": tag, "pool": pool, "rewards": rewards}

    def test_replaces_from_the_same_pool_and_counts_exhaustion(self):
        from scripts.colab_phase3_grpo import refill_zero_variance_groups

        varied, flat = [1.0, 0.0], [0.15, 0.15]
        groups = [self.make("ctx", flat, "c0"), self.make("algo", varied, "a0"),
                  self.make("ctx", flat, "c1"), self.make("algo", flat, "a1")]
        draws, rounds = [], []
        scripted = iter([[varied, flat, varied], [flat]])  # round 1: c0 ok, c1 flat, a1 ok; round 2: c1 flat

        def draw(pool):
            draws.append(pool)
            return f"{pool}-new{len(draws)}"

        def rollout(slots):
            rounds.append([pool for _, pool in slots])
            return [self.make(pool, r, prob) for (prob, pool), r in zip(slots, next(scripted))]

        stats = refill_zero_variance_groups(groups, max_retries=2, draw=draw, rollout=rollout)
        self.assertEqual(rounds, [["ctx", "ctx", "algo"], ["ctx"]])   # each slot keeps its pool: quotas hold
        self.assertEqual(draws, ["ctx", "ctx", "algo", "ctx"])
        self.assertEqual(stats, {"replaced_groups": 2, "resampled_groups": 4, "exhausted_retries": 1})
        self.assertEqual([g["pool"] for g in groups], ["ctx", "algo", "ctx", "algo"])
        self.assertEqual([g["prob"] for g in groups], ["ctx-new1", "a0", "c1", "algo-new3"])

    def test_disabled_and_all_exhausted(self):
        from scripts.colab_phase3_grpo import group_advantages, refill_zero_variance_groups

        flat = [0.0, 0.0]
        groups = [self.make("all", flat, "x"), self.make("all", flat, "y")]
        fail = lambda *a: self.fail("must not resample")  # noqa: E731
        self.assertEqual(refill_zero_variance_groups(groups, max_retries=0, draw=fail, rollout=fail),
                         {"replaced_groups": 0, "resampled_groups": 0, "exhausted_retries": 0})
        stats = refill_zero_variance_groups(groups, max_retries=3, draw=lambda p: "z",
                                            rollout=lambda slots: [self.make(p, flat, q) for q, p in slots])
        self.assertEqual(stats, {"replaced_groups": 0, "resampled_groups": 6, "exhausted_retries": 2})
        adv, active = group_advantages([r for g in groups for r in g["rewards"]], 2)
        self.assertEqual((active, adv), (0, [0.0] * 4))  # the step is skipped as an empty update

    def test_pool_mismatch_is_refused(self):
        from scripts.colab_phase3_grpo import refill_zero_variance_groups

        groups = [self.make("ctx", [0.0, 0.0], "c")]
        with self.assertRaises(RuntimeError):
            refill_zero_variance_groups(groups, max_retries=1, draw=lambda p: "x",
                                        rollout=lambda slots: [self.make("algo", [1.0, 0.0], "x")])


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class PpoUpdateTests(unittest.TestCase):
    def batch(self, model, ref_shift=0.0):
        from scripts.colab_phase3_grpo import sequence_token_logprobs

        g = torch.Generator().manual_seed(4)
        seqs = [torch.randint(0, 13, (1, n), generator=g) for n in (6, 4, 7)]
        p_lens = [2, 2, 3]
        with torch.no_grad():
            old = [sequence_token_logprobs(model, s, p) for s, p in zip(seqs, p_lens)]
        ref = [o + ref_shift for o in old]
        return dict(seqs=seqs, p_lens=p_lens, old_lps=old, ref_lps=ref, advs=[1.0, -1.0, 0.5])

    def update(self, model, opt, b, **kw):
        from scripts.colab_phase3_grpo import ppo_update, sequence_token_logprobs

        cfg = dict(ppo_epochs=2, clip_eps=0.2, clip_eps_high=None, kl_beta=0.015, max_kl=0.15,
                   kl_guard_mode="old_policy", loss_agg="sequence", logprob_fn=sequence_token_logprobs,
                   log=lambda m: None)
        cfg.update(kw)
        return ppo_update(model, opt, list(model.parameters()), **b, **cfg)

    def test_old_policy_guard_ignores_reference_drift(self):
        model = TinyLM(seed=3)
        b = self.batch(model, ref_shift=-3.0)  # far from the reference: KL to ref ~ 2 > max_kl
        m_old, m_ref = copy.deepcopy(model), copy.deepcopy(model)
        out = self.update(m_old, torch.optim.SGD(m_old.parameters(), lr=1e-6), b)
        self.assertEqual(out["ppo_epochs_run"], 2)
        self.assertIsNone(out["kl_guard"])
        self.assertGreater(out["kl"], 0.15)
        self.assertLess(out["step_kl"], 1e-6)
        out_ref = self.update(m_ref, torch.optim.SGD(m_ref.parameters(), lr=1e-6), b, kl_guard_mode="ref")
        self.assertEqual(out_ref["ppo_epochs_run"], 1)  # the v3 rule stops on reference drift
        self.assertEqual(out_ref["kl_guard"], "ref")

    def test_old_policy_guard_discards_a_large_second_update(self):
        model = TinyLM(seed=3)
        b = self.batch(model)
        m2, m1 = copy.deepcopy(model), copy.deepcopy(model)
        out = self.update(m2, torch.optim.SGD(m2.parameters(), lr=50.0), b)
        self.assertEqual(out["ppo_epochs_run"], 1)
        self.assertEqual(out["kl_guard"], "old_policy")
        self.assertGreater(out["step_kl"], 0.15)
        self.update(m1, torch.optim.SGD(m1.parameters(), lr=50.0), b, ppo_epochs=1)
        for a, c in zip(m2.parameters(), m1.parameters()):
            self.assertTrue(torch.equal(a, c), "the rejected epoch leaves no trace")

    def test_sequence_mode_reproduces_the_v3_loop(self):
        from scripts.colab_phase3_grpo import sequence_token_logprobs

        model = TinyLM(seed=5)
        b = self.batch(model, ref_shift=-0.05)
        m_new, m_v3 = copy.deepcopy(model), copy.deepcopy(model)
        o_new, o_v3 = torch.optim.AdamW(m_new.parameters(), lr=1e-2), torch.optim.AdamW(m_v3.parameters(), lr=1e-2)
        out = self.update(m_new, o_new, b, kl_guard_mode="ref")
        n_act = 3
        params = list(m_v3.parameters())
        for _ep in range(2):  # verbatim v3 update
            o_v3.zero_grad(set_to_none=True)
            ep_kl = ep_loss = 0.0
            for k in range(n_act):
                new_lp = sequence_token_logprobs(m_v3, b["seqs"][k], b["p_lens"][k])
                ratio = torch.exp(new_lp - b["old_lps"][k])
                clipped = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2)
                pg_loss = -torch.minimum(ratio * b["advs"][k], clipped * b["advs"][k])
                log_r = torch.clamp(b["ref_lps"][k] - new_lp, -10.0, 10.0)
                kl = torch.exp(log_r) - log_r - 1.0
                seq_loss = (pg_loss + 0.015 * kl).mean() / n_act
                seq_loss.backward()
                ep_kl += float(kl.mean().item()) / n_act
                ep_loss += float(seq_loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            o_v3.step()
            o_v3.zero_grad(set_to_none=True)
            if _ep + 1 < 2 and ep_kl > 0.15:
                break
        for a, c in zip(m_new.parameters(), m_v3.parameters()):
            self.assertTrue(torch.equal(a, c))
        self.assertEqual(out["kl"], ep_kl)
        self.assertEqual(out["loss"], ep_loss)

    def test_token_and_sequence_loss_hand_computed(self):
        model = TinyLM(seed=6)
        b = self.batch(model)
        b["advs"] = [1.0, -1.0, 0.5]
        n_tok = [lp.numel() for lp in b["old_lps"]]  # 4, 2, 4
        for agg, want in (("sequence", -(1.0 - 1.0 + 0.5) / 3),
                          ("token", -(1.0 * n_tok[0] - 1.0 * n_tok[1] + 0.5 * n_tok[2]) / sum(n_tok))):
            m = copy.deepcopy(model)
            out = self.update(m, torch.optim.SGD(m.parameters(), lr=0.0), b, ppo_epochs=1, kl_beta=0.0, loss_agg=agg)
            self.assertAlmostEqual(out["loss"], want, places=6, msg=agg)  # ratio 1 at the first epoch: loss = -adv

    def test_token_mode_gradient_is_the_flat_token_mean(self):
        from scripts.colab_phase3_grpo import grpo_token_terms, sequence_token_logprobs

        model = TinyLM(seed=7)
        b = self.batch(model, ref_shift=-0.1)
        m_a, m_b = copy.deepcopy(model), copy.deepcopy(model)
        self.update(m_a, torch.optim.SGD(m_a.parameters(), lr=1.0), b, ppo_epochs=1, loss_agg="token")
        terms = []
        for k in range(3):
            new_lp = sequence_token_logprobs(m_b, b["seqs"][k], b["p_lens"][k])
            terms.append(grpo_token_terms(new_lp, b["old_lps"][k], b["ref_lps"][k], b["advs"][k],
                                          clip_low=0.2, clip_high=0.2, kl_beta=0.015)[0])
        torch.cat(terms).mean().backward()
        torch.nn.utils.clip_grad_norm_(list(m_b.parameters()), 1.0)
        with torch.no_grad():
            for p in m_b.parameters():
                p.add_(p.grad, alpha=-1.0)
        for a, c in zip(m_a.parameters(), m_b.parameters()):
            self.assertTrue(torch.allclose(a, c, atol=1e-6))


# ---------------------------------------------------------------- soups

@unittest.skipUnless(HAS_TORCH, "torch not installed")
class SoupTests(unittest.TestCase):
    def test_realised_alpha_and_lost_delta_hand_constructed(self):
        from scripts.colab_soup_sweep import interpolate_into

        model = torch.nn.Linear(4, 1, bias=False).to(torch.bfloat16)
        s = torch.tensor([[1.0, 1.0, 0.5, 0.0]])
        g = s + torch.tensor([[1e-3, 0.5, 0.0, 0.25]])
        st = interpolate_into(model, {"weight": s}, {"weight": g}, 0.3, torch.bfloat16, stats=True)
        soup = ((0.7 * s + 0.3 * g)).to(torch.bfloat16)
        self.assertTrue(torch.equal(model.weight.detach(), soup))
        self.assertEqual(st["moving_elements"], 3)
        self.assertAlmostEqual(st["frac_delta_lost"], 1 / 3, places=6)  # 1.0003 rounds back to 1.0
        realised = soup.double() - s.to(torch.bfloat16).double()
        gd = g.double() - s.double()
        self.assertAlmostEqual(st["realised_alpha"], float((realised * gd).sum() / gd.square().sum()), places=6)
        self.assertAlmostEqual(st["realised_norm_ratio"], float(realised.norm() / (0.3 * gd).norm()), places=6)
        self.assertIsNone(interpolate_into(model, {"weight": s}, {"weight": g}, 0.3, torch.bfloat16))

    def test_fp32_parent_sources(self):
        from safetensors.torch import save_file

        from scripts.bf16_optim import FP32_WEIGHTS_FILE
        from scripts.colab_soup_sweep import load_parent_sources

        master = torch.tensor([1.0 + 2 ** -10, 0.3, -2.5])
        bf16_sd = {"w": master.to(torch.bfloat16), "lm_head.weight": master.to(torch.bfloat16)}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self.assertEqual(load_parent_sources(d, bf16_sd)[1], "bf16")
            save_file({"w": master}, str(d / FP32_WEIGHTS_FILE))
            src, kind = load_parent_sources(d, bf16_sd)
            self.assertEqual(kind, "fp32")
            self.assertTrue(torch.equal(src["w"], master))
            self.assertIs(src["lm_head.weight"], bf16_sd["lm_head.weight"])
            self.assertEqual(load_parent_sources(d, bf16_sd, "never")[1], "bf16")
            save_file({"w": master + 0.5}, str(d / FP32_WEIGHTS_FILE))   # weights of another model
            with self.assertRaises(ValueError):
                load_parent_sources(d, bf16_sd)
            save_file({"other": master}, str(d / FP32_WEIGHTS_FILE))
            with self.assertRaises(ValueError):
                load_parent_sources(d, bf16_sd)

    def test_fp32_parents_keep_moves_a_bf16_parent_loses(self):
        from scripts.colab_soup_sweep import interpolate_into

        g = torch.Generator().manual_seed(0)
        s32 = torch.ones(1, 4096) + torch.randn(1, 4096, generator=g) * 1e-3
        g32 = s32 + torch.randn(1, 4096, generator=g) * 3e-3  # a GRPO move smaller than a bf16 step at 1.0
        model = torch.nn.Linear(4096, 1, bias=False).to(torch.bfloat16)
        st32 = interpolate_into(model, {"weight": s32}, {"weight": g32}, 0.5, torch.bfloat16, stats=True)
        st16 = interpolate_into(model, {"weight": s32.to(torch.bfloat16)}, {"weight": g32.to(torch.bfloat16)},
                                0.5, torch.bfloat16, stats=True)
        self.assertLess(abs(st32["realised_alpha"] - 0.5), abs(st16["realised_alpha"] - 0.5))


# ---------------------------------------------------------------- docs, wiring and launcher

class WiringTests(unittest.TestCase):
    def test_grpo_docstring_matches_the_reward_table(self):
        import ast

        doc = ast.get_docstring(ast.parse((REPO / "scripts/colab_phase3_grpo.py").read_text()))
        src = (REPO / "scripts/colab_phase3_grpo.py").read_text()
        for line, code in (("-0.25: the code redeclares", 'return -0.25, "redeclaration"'),
                           ("marker_in_code", 'return -0.25, "marker_in_code"'),
                           ("-0.15: missing/empty", 'return -0.15, "empty"'),
                           ("-0.05: compile error in an unfenced", "(0.0 if has_fence else -0.05)"),
                           ("0.00: compile error in a fenced", "(0.0 if has_fence else -0.05)"),
                           ("+0.15: compiles but", "compile_reward: float = 0.15"),
                           ("+1.00: compiles and the tests print", 'return 1.0, "pass"')):
            self.assertIn(line, doc)
            self.assertIn(code, src)
        self.assertNotIn("+0.25: compiles cleanly", doc)

    def test_scale_runner_passes_the_new_flags(self):
        src = (REPO / "scripts/colab_scale_run_all.py").read_text()
        for flag in ('"--precision", args.precision', '"--save-fp32-weights", args.save_fp32_weights',
                     '"--kl-guard-mode", args.grpo_kl_guard_mode', '"--logprob-temp", args.grpo_logprob_temp',
                     '"--loss-agg", args.grpo_loss_agg', '"--advantage-norm", args.grpo_advantage_norm',
                     '"--max-zero-var-retries"', '"--clip-eps-high"', '"--fp32-parents", args.soup_fp32_parents'):
            self.assertIn(flag, src)
        self.assertEqual(src.count('"--precision", args.precision'), 2)  # SFT and GRPO

    def test_launcher_bundles_the_new_modules(self):
        from scripts.make_phase_launcher import DEFAULT_PATHS, build_launcher

        for rel in ("scripts/bf16_optim.py", "scripts/colab_soup_sweep.py", "scripts/colab_scale_run_all.py",
                    "scripts/train_state.py", "scripts/lora_utils.py"):
            self.assertIn(rel, DEFAULT_PATHS)
        import base64
        import contextlib
        import re

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "launcher.py"
            with contextlib.redirect_stdout(io.StringIO()):
                build_launcher(out, ["scripts/colab_scale_run_all.py", "--size", "1.5b"],
                               include_paths=["scripts/bf16_optim.py", "scripts/colab_soup_sweep.py"])
            b64 = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', out.read_text()).group(1)
            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:xz") as tf:
                self.assertEqual(sorted(tf.getnames()), ["scripts/bf16_optim.py", "scripts/colab_soup_sweep.py"])


if __name__ == "__main__":
    unittest.main()
