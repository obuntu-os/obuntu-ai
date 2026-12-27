"""Unit tests for tools/training/actor/interpolate_lora.py."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import interpolate_lora as IL  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class InterpolateLoraTests(unittest.TestCase):
    def test_rejects_bad_alpha_without_torch(self) -> None:
        with self.assertRaises(ValueError):
            IL.blend_state_dicts({}, {}, -0.1)
        with self.assertRaises(ValueError):
            IL.blend_state_dicts({"a": 1}, {"b": 1}, 0.5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_blend_state_dicts_exact_linear_and_diagnostics(self) -> None:
        import torch

        base = {"a": torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "b": torch.tensor([2.0, 4.0])}
        new = {"a": torch.tensor([[3.0, 2.0], [0.0, 1.0]]), "b": torch.tensor([6.0, 0.0])}
        out, diag = IL.blend_state_dicts(base, new, 0.25)
        self.assertTrue(torch.allclose(out["a"], torch.tensor([[1.5, 0.5], [0.0, 1.0]])))
        self.assertTrue(torch.allclose(out["b"], torch.tensor([3.0, 3.0])))
        self.assertEqual(diag["alpha"], 0.25)
        self.assertGreater(diag["delta_l2"], 0.0)
        self.assertGreater(diag["cosine_sim"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_blend_rejects_bad_alpha_keys_or_shapes(self) -> None:
        import torch

        a = {"k": torch.ones(2, 2)}
        b = {"k": torch.ones(2, 2)}
        with self.assertRaises(ValueError):
            IL.blend_state_dicts(a, b, 1.5)
        with self.assertRaises(ValueError):
            IL.blend_state_dicts(a, {"other": torch.ones(2, 2)}, 0.5)
        with self.assertRaises(ValueError):
            IL.blend_state_dicts(a, {"k": torch.ones(2, 3)}, 0.5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_roundtrip_adapter_dirs(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            d1, d2, out = root / "base", root / "new", root / "out"
            d1.mkdir()
            d2.mkdir()
            (d1 / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
            (d2 / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
            IL.save_adapter_weights({"lora_A": torch.zeros(4, 4)}, d1, fmt="bin")
            IL.save_adapter_weights({"lora_A": torch.ones(4, 4) * 2.0}, d2, fmt="bin")
            rc = IL.main(["--base-adapter", str(d1), "--new-adapter", str(d2), "--out", str(out), "--alphas", "0.25,0.5"])
            self.assertEqual(rc, 0)
            w25, _ = IL.load_adapter_weights(out / "alpha_0.25")
            w50, _ = IL.load_adapter_weights(out / "alpha_0.5")
            self.assertTrue(torch.allclose(w25["lora_A"], torch.ones(4, 4) * 0.5))
            self.assertTrue(torch.allclose(w50["lora_A"], torch.ones(4, 4) * 1.0))
            self.assertTrue((out / "alpha_0.5" / "adapter_config.json").is_file())
            self.assertTrue((out / "alpha_0.5" / "blend_meta.json").is_file())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_delta_blend_is_exact_across_ranks(self) -> None:
        import torch

        torch.manual_seed(0)
        ka, kb = "m.lora_A.weight", "m.lora_B.weight"
        b = {ka: torch.randn(2, 5), kb: torch.randn(7, 2)}
        n = {ka: torch.randn(3, 5), kb: torch.randn(7, 3)}
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for name, sd, cfg in (("base", b, {"r": 2, "lora_alpha": 4}), ("new", n, {"r": 3, "lora_alpha": 3})):
                (root / name).mkdir()
                (root / name / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
                IL.save_adapter_weights(sd, root / name, fmt="bin")
            IL.main(["--base-adapter", str(root / "base"), "--new-adapter", str(root / "new"),
                     "--out", str(root / "out"), "--alphas", "0.25", "--space", "delta"])
            w, _ = IL.load_adapter_weights(root / "out")
            cfg = json.loads((root / "out" / "adapter_config.json").read_text())
        self.assertEqual((cfg["r"], cfg["lora_alpha"]), (5, 5))
        want = 0.75 * 2.0 * b[kb] @ b[ka] + 0.25 * 1.0 * n[kb] @ n[ka]
        self.assertTrue(torch.allclose(w[kb] @ w[ka], want, atol=1e-6))

    def test_delta_blend_refuses_non_plain_lora(self) -> None:
        with self.assertRaises(ValueError):
            IL.plain_scale({"r": 8, "lora_alpha": 16, "use_dora": True})


if __name__ == "__main__":
    unittest.main()
