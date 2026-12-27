"""Unit tests for Experiment 2 KL anchoring and pseudo-rehearsal in actor_text_lite_train.py."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import actor_text_lite_train as AT  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class AnchoredRetrainTests(unittest.TestCase):
    def test_replace_with_teacher_answers_skips_new_rows(self) -> None:
        rows = [
            {"id": "old-1", "system": "s", "user": "u1", "answer": "orig1"},
            {"id": "old-2", "system": "s", "user": "u2", "assistant": "orig2"},
            {"id": "new-1", "system": "s", "user": "u3", "answer": "new_ans", "_anchor_skip": True},
        ]
        out = AT.replace_with_teacher_answers(rows, {"old-1": "teacher1", "old-2": "teacher2", "new-1": "wrong"})
        self.assertEqual(out[0]["answer"], "teacher1")
        self.assertEqual(out[1]["assistant"], "teacher2")
        self.assertEqual(out[2]["answer"], "new_ans")

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_compute_anchored_loss_zero_kl_when_identical(self) -> None:
        import torch

        logits = torch.tensor([[[2.0, -1.0, 0.5], [-0.5, 1.5, 0.0]]], requires_grad=True)
        targets = torch.tensor([[0, 1]])
        tot0, ce0, kl0 = AT.compute_anchored_loss(logits, targets, teacher_logits=logits.detach(), kl_beta=0.0)
        self.assertIsNone(kl0)
        self.assertAlmostEqual(float(tot0.detach()), float(ce0), places=5)

        tot1, ce1, kl1 = AT.compute_anchored_loss(logits, targets, teacher_logits=logits.detach(), kl_beta=0.5)
        self.assertIsNotNone(kl1)
        self.assertAlmostEqual(float(kl1), 0.0, places=5)
        self.assertAlmostEqual(float(tot1.detach()), float(ce1), places=5)

        # Divergent teacher produces positive KL and gradients flow
        teacher = torch.tensor([[[-2.0, 3.0, 0.0], [2.0, -1.0, 0.0]]])
        tot2, ce2, kl2 = AT.compute_anchored_loss(logits, targets, teacher_logits=teacher, kl_beta=0.5)
        self.assertGreater(float(kl2), 0.1)
        self.assertGreater(float(tot2.detach()), float(ce2))
        tot2.backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
