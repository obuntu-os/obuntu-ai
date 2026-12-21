#!/usr/bin/env python3
"""Unit tests for tools/training/gpu_meter.py (GPU-side running mean, fused-AdamW gate, prefetch)
and the sync-free batch helpers that use it. torch-dependent cases skip without torch."""
from __future__ import annotations

import pathlib
import sys
import unittest

TRAINING = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING))

import gpu_meter as GM  # noqa: E402  (importable without torch)

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


class PrefetchTests(unittest.TestCase):
    def test_order_and_values(self) -> None:
        self.assertEqual(list(GM.prefetch(lambda x: x * 2, range(6), depth=2)), [0, 2, 4, 6, 8, 10])

    def test_empty(self) -> None:
        self.assertEqual(list(GM.prefetch(lambda x: x, [])), [])

    def test_exception_surfaces_at_its_item(self) -> None:
        def f(x):
            if x == 2:
                raise ValueError("boom")
            return x
        it = GM.prefetch(f, range(5))
        self.assertEqual([next(it), next(it)], [0, 1])
        with self.assertRaises(ValueError):
            next(it)


class RunningMeanPythonTests(unittest.TestCase):
    def test_python_numbers_weighted(self) -> None:
        m = GM.RunningMean()
        m.update(2.0, 3)
        m.update(4.0, 1)
        self.assertAlmostEqual(m.compute(), 10.0 / 4)

    def test_empty_is_zero_and_reset(self) -> None:
        m = GM.RunningMean()
        self.assertEqual(m.compute(), 0.0)
        m.update(5.0)
        self.assertAlmostEqual(m.pop(), 5.0)
        self.assertEqual(m.compute(), 0.0)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class RunningMeanTorchTests(unittest.TestCase):
    def test_cpu_tensor_matches_python_mean(self) -> None:
        vals = [0.5, 1.25, 3.0, 2.75]
        m = GM.RunningMean()
        for v in vals:
            m.update(torch.tensor(v, requires_grad=True) * 1.0)   # grad-carrying: must be detached
        self.assertAlmostEqual(m.compute(), sum(vals) / len(vals), places=6)

    def test_weighted_tensor_and_mixed(self) -> None:
        m = GM.RunningMean()
        m.update(torch.tensor(2.0), 10)
        m.update(1.0, 5)
        self.assertAlmostEqual(m.compute(), (20.0 + 5.0) / 15)

    def test_update_does_not_alias_input(self) -> None:
        m = GM.RunningMean()
        t = torch.tensor(1.0)
        m.update(t)
        m.update(t)
        self.assertEqual(float(t), 1.0)
        self.assertAlmostEqual(m.compute(), 1.0)

    @unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(), "needs CUDA")
    def test_cuda_accumulator_stays_on_device_until_compute(self) -> None:
        m = GM.RunningMean()
        for v in (1.0, 2.0, 6.0):
            m.update(torch.tensor(v, device="cuda"))
        self.assertTrue(m._sum.is_cuda)
        self.assertAlmostEqual(m.compute(), 3.0)

    def test_fused_kwargs_cpu_is_empty(self) -> None:
        p = torch.nn.Parameter(torch.zeros(2))
        self.assertEqual(GM.fused_adamw_kwargs([p]), {})
        self.assertEqual(GM.fused_adamw_kwargs([{"params": [p]}]), {})
        self.assertEqual(GM.fused_adamw_kwargs([]), {})

    @unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(), "needs CUDA")
    def test_fused_kwargs_cuda(self) -> None:
        p = torch.nn.Parameter(torch.zeros(2, device="cuda"))
        self.assertEqual(GM.fused_adamw_kwargs([p]), {"fused": True})
        self.assertEqual(GM.fused_adamw_kwargs([{"params": [p]}]), {"fused": True})
        opt = torch.optim.AdamW([p], lr=1e-3, **GM.fused_adamw_kwargs([p]))
        (p.sum()).backward()
        opt.step()


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TrainS2CollateTests(unittest.TestCase):
    def test_sel_matches_boolean_mask_path(self) -> None:
        import numpy as np  # noqa: F401
        import train_s2 as S2
        rows = [
            {"input_ids": [5, 6, 7, 8, 9], "labels": [-100, -100, 7, 8, 9]},
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4, 4, 4, 4], "labels": [-100, -100, -100, -100]},
        ]
        x, y, att, sel, n_real = S2.collate(rows, [0, 1, 2], 0, torch.device("cpu"))
        self.assertEqual(n_real, 12)
        self.assertEqual(n_real, int(att.sum()))
        L = x.shape[1]
        mask = y[:, 1:] != -100
        h = torch.arange(x.numel()).reshape(x.shape)           # stand-in for hidden states
        self.assertTrue(torch.equal(h[:, :-1][mask], h.reshape(-1).index_select(0, sel)))
        self.assertTrue(torch.equal(y[:, 1:][mask], y.reshape(-1).index_select(0, sel + 1)))
        self.assertEqual(sel.numel(), int(mask.sum()))
        self.assertEqual(L, 5)

    def test_no_targets(self) -> None:
        import train_s2 as S2
        rows = [{"input_ids": [1, 2], "labels": [-100, -100]}]
        _, _, _, sel, n_real = S2.collate(rows, [0], 0, torch.device("cpu"))
        self.assertEqual(sel.numel(), 0)
        self.assertEqual(n_real, 2)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class DetectLossTests(unittest.TestCase):
    def test_loss_parts_are_detached_tensors(self) -> None:
        sys.path.insert(0, str(TRAINING / "screen"))
        sys.path.insert(0, str(TRAINING.parent / "datasets"))
        try:
            import detect as D
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"detect import failed: {e}")
        B, K, H, W = 2, 3, 8, 8
        torch.manual_seed(0)
        out = (torch.rand(B, 4, H, W).clamp(0.01, 0.99).requires_grad_(), torch.rand(B, 2, H, W).requires_grad_(),
               torch.rand(B, 2, H, W).requires_grad_())
        hm = torch.zeros(B, 4, H, W)
        ind = torch.randint(0, H * W, (B, K))
        wh, off = torch.rand(B, K, 2), torch.rand(B, K, 2)
        mask = torch.ones(B, K)
        loss, parts = D.loss_fn(out, hm, ind, wh, off, mask)
        self.assertTrue(loss.requires_grad)
        for p in parts:
            self.assertIsInstance(p, torch.Tensor)
            self.assertFalse(p.requires_grad)
            self.assertEqual(p.dim(), 0)
        self.assertAlmostEqual(float(loss.detach()), float(parts[0] + 0.5 * parts[1] + parts[2]), places=5)


if __name__ == "__main__":
    unittest.main()
