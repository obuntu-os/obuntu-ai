#!/usr/bin/env python3
"""Unit tests for Stage-0 semantic geometry distillation into from-scratch obuntu-enc."""
from __future__ import annotations

import pathlib
import sys
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "training" / "scratch"))

if HAS_TORCH:
    import distill_s1_scratch as D  # noqa: E402


class DistillS1ScratchTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_extract_clean_sentences_filters_noise_and_dedups(self) -> None:
        docs = [
            "Short. This is a perfectly fine English sentence about desktop computers! "
            "Visit https://example.com for more info. "
            "This is a perfectly fine English sentence about desktop computers! "
            "12345 67890 11111 22222 33333. "
            "Can someone explain how Linux handles audio routing cleanly?",
        ]
        out = D.extract_clean_sentences(docs, min_words=4, max_words=25, max_sentences=10, seed=1)
        self.assertEqual(len(out), 2)
        self.assertTrue(all("https://" not in s for s in out))

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_embedding_geometry_loss_zero_on_match_and_gradients_align(self) -> None:
        torch.manual_seed(0)
        t = torch.randn(8, 384)
        loss_eq, cos_eq, rel_eq = D.embedding_geometry_loss(t, t)
        self.assertLess(float(loss_eq.detach()), 1e-5)
        self.assertLess(cos_eq, 1e-5)
        self.assertLess(rel_eq, 1e-5)

        s = (t + 0.5 * torch.randn_like(t)).detach().requires_grad_(True)
        loss, cos_l, rel_l = D.embedding_geometry_loss(s, t)
        self.assertGreater(float(loss.detach()), 0.05)
        self.assertGreater(cos_l, 0.01)
        self.assertGreater(rel_l, 1e-4)
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertGreater(float(s.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
