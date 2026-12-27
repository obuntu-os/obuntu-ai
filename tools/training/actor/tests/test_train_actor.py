#!/usr/bin/env python3
"""Unit tests for tools/training/actor/train_actor.py (KD loss, LoRAEMA, view crop)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import train_actor as TA  # noqa: E402


class TrainActorTests(unittest.TestCase):
    def test_load_row_image_applies_view_crop_and_area_cap(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "screen.png"
            Image.new("RGB", (2000, 1000), color=(10, 20, 30)).save(p)
            cropped = TA.load_row_image(p, view=[100, 200, 612, 532], max_pixels=1_350_000)
            self.assertEqual(cropped.size, (512, 332))

            capped = TA.load_row_image(p, view=None, max_pixels=500_000)
            self.assertLessEqual(capped.width * capped.height, 505_000)
            self.assertGreater(capped.width, capped.height)

    def test_compute_kd_loss_matches_ce_when_disabled_and_backprops_when_enabled(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not installed")

        torch.manual_seed(0)
        logits = torch.randn(4, 32, requires_grad=True)
        tgt = torch.tensor([3, 7, 11, 2], dtype=torch.long)

        ce_ref = F.cross_entropy(logits, tgt)
        loss_no_kd = TA.compute_kd_loss(logits, tgt, kd_topk=None, kd_alpha=0.5, kd_temp=2.0)
        self.assertAlmostEqual(float(loss_no_kd), float(ce_ref), places=5)

        # Teacher distribution peaked on target + neighbor tokens
        kd_topk = [
            [[3, -0.2], [4, -1.8], [2, -3.0]],
            [[7, -0.1], [8, -2.5]],
            [[11, -0.3], [12, -1.5]],
            [[2, -0.05], [1, -3.5]],
        ]
        loss_kd = TA.compute_kd_loss(logits, tgt, kd_topk=kd_topk, kd_alpha=0.5, kd_temp=2.0)
        self.assertGreater(float(loss_kd), 0.0)
        loss_kd.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

        # Exact zero KL when student logits equal teacher logprobs on the top-k support (with huge margin)
        sharp = torch.full((1, 8), -100.0)
        sharp[0, 2] = -0.1
        sharp[0, 3] = -2.3
        kd_exact = [[[2, -0.1], [3, -2.3]]]
        loss_only_kd = TA.compute_kd_loss(sharp, torch.tensor([2]), kd_topk=kd_exact, kd_alpha=1.0, kd_temp=2.0)
        self.assertAlmostEqual(float(loss_only_kd), 0.0, places=4)

    def test_lora_ema_updates_and_restores_weights_on_save(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(4))
                self.frozen = nn.Parameter(torch.zeros(4), requires_grad=False)
                self.saved_w = None

            def save_pretrained(self, path) -> None:
                self.saved_w = self.w.detach().clone()

        m = DummyModel()
        ema = TA.LoRAEMA(m, decay=0.9)
        with torch.no_grad():
            m.w.fill_(5.0)
        ema.update(m, step=1)
        # step=1 -> d = min(0.9, 2/11) = 2/11; shadow = 1*(2/11) + 5*(9/11) = 47/11
        expected = 47.0 / 11.0
        self.assertAlmostEqual(float(ema.shadow["w"][0]), expected, places=4)

        ema.save_pretrained(m, pathlib.Path("/tmp/unused"))
        self.assertAlmostEqual(float(m.saved_w[0]), expected, places=4)
        # Original live weights must be restored after saving EMA!
        self.assertAlmostEqual(float(m.w[0]), 5.0, places=5)


if __name__ == "__main__":
    unittest.main()
