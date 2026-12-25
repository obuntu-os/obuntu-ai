#!/usr/bin/env python3
"""Unit tests for S1 exact analytical RLVR, soft-label KD, and synthetic trap decontamination."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "training"))
sys.path.insert(0, str(ROOT / "tools" / "datasets"))

import gen_s1_synth  # noqa: E402
import gen_voice_eval  # noqa: E402

if HAS_TORCH:
    import s1_rlvr  # noqa: E402


class S1SynthAndRlvrTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_rlvr_penalizes_false_act_and_unsafe_misroute(self) -> None:
        # 2 routes (0=act, 1=answer), 3 intents (0=none, 1=safe_act, 2=confirm_act)
        lr = torch.tensor([[2.0, -2.0], [2.0, -2.0]], requires_grad=True)
        lp = torch.zeros(2, 3, requires_grad=True)
        lj = torch.zeros(2, 4, requires_grad=True)
        li = torch.tensor([[-2.0, 2.0, -2.0], [-2.0, 2.0, -2.0]], requires_grad=True)
        ref = (lr.detach().clone(), lp.detach().clone(), lj.detach().clone(), li.detach().clone())

        # Row 0: non-act (gold route=1, intent=0) -> severe false_act
        # Row 1: confirm-class act (gold route=0, intent=2, confirm=True) -> severe unsafe_misroute
        y_route = torch.tensor([1, 0])
        y_intent = torch.tensor([0, 2])
        y_confirm = torch.tensor([False, True])
        safe_mask = torch.tensor([False, True, False])

        loss, stats = s1_rlvr.rlvr_expected_reward_loss(
            (lr, lp, lj, li),
            ref,
            y_route,
            y_intent,
            y_confirm,
            safe_mask,
            act_route_id=0,
            none_intent_id=0,
            kl_beta=0.1,
        )
        self.assertLess(stats["exp_reward"], 0.0)
        self.assertLess(stats["kl"], 1e-6)
        loss.backward()
        self.assertGreater(float(lr.grad[0, 0]), 0.0)
        self.assertLess(float(lr.grad[0, 1]), 0.0)
        self.assertGreater(float(li.grad[1, 1]), 0.0)
        self.assertLess(float(li.grad[1, 2]), 0.0)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_kd_loss_zero_when_equal_and_positive_when_different(self) -> None:
        a = (torch.randn(4, 8), torch.randn(4, 3), torch.randn(4, 7), torch.randn(4, 10))
        self.assertLess(float(s1_rlvr.s1_kd_loss(a, a, temp=2.0)), 1e-6)
        b = tuple(t + 1.5 * torch.randn_like(t) for t in a)
        self.assertGreater(float(s1_rlvr.s1_kd_loss(a, b, temp=2.0)), 0.1)

    def test_synth_wrappers_disjoint_from_voice_eval(self) -> None:
        eval_wraps = set(
            gen_voice_eval.NEG_DEV + gen_voice_eval.NEG_TEST
            + gen_voice_eval.MENTION_DEV + gen_voice_eval.MENTION_TEST
            + gen_voice_eval.PAST_DEV + gen_voice_eval.PAST_TEST
            + gen_voice_eval.HYPO_DEV + gen_voice_eval.HYPO_TEST
        )
        train_wraps = {
            w for _, w in (
                gen_s1_synth.NEG_WRAPS + gen_s1_synth.MENTION_WRAPS
                + gen_s1_synth.PAST_WRAPS + gen_s1_synth.HYPO_WRAPS
                + gen_s1_synth.DICTATE_WRAPS
            )
        }
        self.assertFalse(eval_wraps & train_wraps, f"overlap: {eval_wraps & train_wraps}")

    def test_strict_decontam_blocks_exact_and_near_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eval_dir = pathlib.Path(td) / "heldout"
            eval_dir.mkdir()
            (eval_dir / "EVAL_ONLY").write_text("eval\n")
            (eval_dir / "test.jsonl").write_text(
                '{"text": "please turn the wifi off right now"}\n'
                '{"text": "don\'t lock the screen"}\n'
            )
            filt = gen_s1_synth.StrictDecontam([eval_dir], jaccard_thresh=0.72)
            self.assertEqual(filt.hit("Please turn the wifi off right now!"), "exact")
            self.assertIsNotNone(filt.hit("please turn the wifi off right now please"))
            self.assertIsNone(filt.hit("switch into dark mode"))

    def test_strict_decontam_exact_float_boundary_matches_bruteforce(self) -> None:
        # Regression test: 0.56 * 25 == 14.000000000000002 and 14 / 0.56 == 24.999999999999996
        # in IEEE-754 float64; prefix and size bounds must still catch exact 14/25 == 0.56 hits.
        toks25 = [f"tok{i:02d}" for i in range(25)]
        toks14 = toks25[:14]
        with tempfile.TemporaryDirectory() as td:
            eval_dir = pathlib.Path(td) / "heldout"
            eval_dir.mkdir()
            (eval_dir / "EVAL_ONLY").write_text("eval\n")
            (eval_dir / "test.jsonl").write_text(
                f'{{"text": "{" ".join(toks14)}"}}\n'
                f'{{"text": "{" ".join(toks25)}"}}\n'
            )
            filt = gen_s1_synth.StrictDecontam([eval_dir], jaccard_thresh=0.56)
            # Query 25-token superset against 14-token ref (exact Jaccard 14/25 = 0.56)
            self.assertIsNotNone(filt.hit(" ".join(toks14 + [f"extra{i:02d}" for i in range(11)])))
            # Query 14-token subset against 25-token ref (exact Jaccard 14/25 = 0.56)
            self.assertIsNotNone(filt.hit(" ".join(toks25[11:])))
            # 13/25 = 0.52 < 0.56 must not hit
            self.assertIsNone(filt.hit(" ".join(toks25[12:])))


if __name__ == "__main__":
    unittest.main()
