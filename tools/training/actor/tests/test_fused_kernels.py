"""Unit tests for tools/training/fused_kernels.py (capability gate, attention choice, loss parity).

The gate tests need neither torch nor a GPU. The parity tests need torch + CUDA + liger-kernel (Triton) and
are skipped elsewhere (CI has no torch).
"""
from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

TRAINING = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(TRAINING / "actor"))
import fused_kernels as FK  # noqa: E402

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
except ImportError:      # CI
    torch = None
    HAVE_CUDA = False
try:
    import liger_kernel  # noqa: F401
    HAVE_LIGER = True
except ImportError:
    HAVE_LIGER = False


class _Cfg:
    model_type = "qwen3"


class _Model:
    """Stand-in HF model: the gate must return before touching it."""
    config = _Cfg()


class CapabilityGateTests(unittest.TestCase):
    def test_t4_is_a_noop_even_with_liger_importable(self) -> None:
        logs: list[str] = []
        with mock.patch.object(FK, "_has", return_value=True), \
                mock.patch.object(FK, "_liger_fn", side_effect=AssertionError("liger must not be touched on sm_75")):
            rep = FK.apply_fused_kernels(_Model(), "qwen3", capability=(7, 5), log=logs.append)
        self.assertFalse(rep.active)
        self.assertFalse(rep.flce)
        self.assertEqual(rep.applied, [])
        self.assertIn("7.5", rep.reason)
        self.assertTrue(logs and "off" in logs[0])

    def test_gate_uses_cuda_capability_when_not_given(self) -> None:
        for cap in ((7, 5), (6, 0), None):
            with mock.patch.object(FK, "cuda_capability", return_value=cap), \
                    mock.patch.object(FK, "_liger_fn", side_effect=AssertionError("must not run")):
                rep = FK.apply_fused_kernels(_Model(), "qwen3", log=lambda m: None)
            self.assertFalse(rep.active, cap)
            self.assertTrue(rep.reason, cap)

    def test_missing_liger_and_unknown_arch_are_noops(self) -> None:
        with mock.patch.object(FK, "_has", return_value=False):
            rep = FK.apply_fused_kernels(_Model(), "qwen3", capability=(8, 9), log=lambda m: None)
        self.assertFalse(rep.active)
        self.assertIn("not installed", rep.reason)
        with mock.patch.object(FK, "_has", return_value=True):
            rep = FK.apply_fused_kernels(_Model(), "llama4_text_made_up", capability=(8, 9), log=lambda m: None)
        self.assertFalse(rep.active)
        self.assertIn("no Liger patch wired", rep.reason)

    def test_arch_defaults_to_model_config(self) -> None:
        with mock.patch.object(FK, "_has", return_value=False):
            rep = FK.apply_fused_kernels(_Model(), capability=(8, 9), log=lambda m: None)
        self.assertEqual(rep.arch, "qwen3")

    def test_qwen_families_are_wired(self) -> None:
        for fam in ("qwen2", "qwen3", "qwen3_vl", "qwen3_5"):
            self.assertIn(fam, FK.LIGER_FAMILIES)

    def test_attn_choice(self) -> None:
        q = lambda m: None          # noqa: E731
        self.assertEqual(FK.resolve_attn("sdpa", capability=(8, 9), log=q), "sdpa")
        with mock.patch.object(FK, "_fa2_available", return_value=(True, "stub")):
            self.assertEqual(FK.resolve_attn("auto", capability=(8, 9), log=q), "flash_attention_2")
            self.assertEqual(FK.resolve_attn("flash_attention_2", capability=(8, 9), log=q), "flash_attention_2")
            for cap in ((7, 5), (6, 0), None):           # T4 / P100 / no GPU: never FA2
                self.assertEqual(FK.resolve_attn("auto", capability=cap, log=q), "sdpa")
                self.assertEqual(FK.resolve_attn("flash_attention_2", capability=cap, log=q), "sdpa")
        with mock.patch.object(FK, "_fa2_available", return_value=(False, "stub")):
            self.assertEqual(FK.resolve_attn("auto", capability=(8, 9), log=q), "sdpa")
        with self.assertRaises(ValueError):
            FK.resolve_attn("flash_attention_3")

    def test_load_pretrained_falls_back_to_sdpa(self) -> None:
        calls: list[str] = []

        class Loader:
            @staticmethod
            def from_pretrained(base, attn_implementation, **kw):
                calls.append(attn_implementation)
                if attn_implementation != "sdpa":
                    raise ImportError("no FA2 build")
                return "model"

        with mock.patch.object(FK, "_fa2_available", return_value=(True, "stub")):
            out = FK.load_pretrained(Loader, "x", "auto", capability=(8, 9), log=lambda m: None)
        self.assertEqual(out, ("model", "sdpa"))
        self.assertEqual(calls, ["flash_attention_2", "sdpa"])


def _tiny(model_type: str, dtype):
    import transformers
    common = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    if model_type == "qwen2":
        cfg = transformers.Qwen2Config(**common)
    else:
        cfg = transformers.Qwen3Config(head_dim=16, **common)
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(cfg, dtype=dtype).to("cuda")


def _batch():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 512, (3, 40), generator=g)
    y = x.clone()
    y[:, :15] = -100
    y[2, 30:] = -100
    att = torch.ones_like(x)
    att[2, 34:] = 0                                     # right padding on one row
    return x.cuda(), y.cuda(), att.cuda()


@unittest.skipUnless(HAVE_CUDA and HAVE_LIGER, "needs torch + an sm_80+ GPU + liger-kernel")
class LossParityTests(unittest.TestCase):
    def _check(self, model_type: str) -> None:
        import train_s2
        dtype = torch.bfloat16
        model = _tiny(model_type, dtype)
        x, y, att = _batch()
        # baseline first: Liger's RoPE patch replaces a module-level function for the whole process
        base_loss, n = train_s2.lm_loss(model, x, y, att, chunk=16)
        base_loss.backward()
        base_g = model.model.layers[0].self_attn.q_proj.weight.grad.float().clone()
        model.zero_grad()

        rep = FK.apply_fused_kernels(model, model_type, log=lambda m: None)
        self.assertTrue(rep.flce)
        self.assertEqual(set(rep.applied), {"rope", "rms_norm", "swiglu"})
        fused_loss, n2 = train_s2.lm_loss(model, x, y, att, chunk=16, flce=True)
        fused_loss.backward()
        fused_g = model.model.layers[0].self_attn.q_proj.weight.grad.float()
        self.assertEqual(n, n2)
        self.assertAlmostEqual(float(fused_loss), float(base_loss), delta=0.02 * float(base_loss))
        cos = torch.nn.functional.cosine_similarity(base_g.flatten(), fused_g.flatten(), dim=0)
        self.assertGreater(float(cos), 0.98)

    def test_qwen2_loss_and_grad_parity(self) -> None:
        self._check("qwen2")

    def test_qwen3_loss_and_grad_parity(self) -> None:
        self._check("qwen3")

    def test_flce_matches_logits_ce_in_fp32(self) -> None:
        h = torch.randn(50, 64, device="cuda", requires_grad=True)
        w = torch.randn(512, 64, device="cuda")
        t = torch.randint(0, 512, (50,), device="cuda")
        ref = torch.nn.functional.cross_entropy(h @ w.T, t, reduction="sum")
        ref.backward()
        g_ref = h.grad.clone()
        h.grad = None
        out = FK.fused_linear_ce(h, w, t, reduction="sum")
        out.backward()
        self.assertAlmostEqual(float(out), float(ref), delta=1e-3 * float(ref))
        self.assertTrue(torch.allclose(h.grad, g_ref, atol=1e-3, rtol=1e-3))

    def test_actor_answer_loss_answer_positions_only(self) -> None:
        import train_actor
        model = _tiny("qwen3", torch.bfloat16)
        ids = torch.randint(0, 512, (1, 40), device="cuda")
        batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        n_prompt = 25
        base = train_actor.answer_loss(model, batch, n_prompt, flce=False)
        FK.apply_fused_kernels(model, "qwen3", log=lambda m: None)
        fused = train_actor.answer_loss(model, batch, n_prompt, flce=True)
        self.assertAlmostEqual(float(fused), float(base), delta=0.02 * float(base))


if __name__ == "__main__":
    unittest.main()
