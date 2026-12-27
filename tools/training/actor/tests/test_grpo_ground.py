"""Unit tests for tools/training/actor/grpo_ground.py."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grpo_ground as GG  # noqa: E402


class GrpoGroundTests(unittest.TestCase):
    def test_compute_grounding_reward_exact_hit_vs_miss_vs_malformed(self) -> None:
        bbox = (0.4, 0.4, 0.6, 0.6)
        r_hit, hit = GG.compute_grounding_reward("(500, 500)", bbox)
        self.assertTrue(hit)
        self.assertAlmostEqual(r_hit, 1.5, places=3)

        r_near, hit_near = GG.compute_grounding_reward("(620, 500)", bbox)
        self.assertFalse(hit_near)
        self.assertGreater(r_near, 0.2)
        self.assertLess(r_near, 0.5)

        r_far, hit_far = GG.compute_grounding_reward("(0, 0)", bbox)
        self.assertFalse(hit_far)
        self.assertLess(r_far, r_near)

        r_bad, hit_bad = GG.compute_grounding_reward("I cannot find it", bbox)
        self.assertFalse(hit_bad)
        self.assertEqual(r_bad, -0.5)

    def test_compute_grounding_reward_gaussian_tight_center_pull(self) -> None:
        tiny = (0.49, 0.49, 0.51, 0.51)
        r_center, hit_c = GG.compute_grounding_reward("(500, 500)", tiny, reward_mode="gaussian")
        r_edge, hit_e = GG.compute_grounding_reward("(509, 509)", tiny, reward_mode="gaussian")
        r_miss, hit_m = GG.compute_grounding_reward("(540, 500)", tiny, reward_mode="gaussian")
        self.assertTrue(hit_c)
        self.assertTrue(hit_e)
        self.assertFalse(hit_m)
        self.assertGreater(r_center, r_edge)
        self.assertGreater(r_edge, r_miss)
        self.assertGreater(r_miss, 0.2)

    def test_group_advantages_normalized_and_constant_zero(self) -> None:
        self.assertEqual(GG.group_advantages([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0])
        adv = GG.group_advantages([1.5, 0.3, 0.3, -0.5])
        self.assertAlmostEqual(sum(adv), 0.0, places=3)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[-1], 0.0)

    def test_dr_grpo_advantages_skip_std_division(self) -> None:
        adv = GG.group_advantages([1.5, 0.3, 0.3, -0.5], scale="none")
        self.assertAlmostEqual(sum(adv), 0.0, places=9)
        self.assertAlmostEqual(adv[0], 1.5 - 0.4, places=9)
        self.assertEqual(GG.group_advantages([0.2, 0.2], scale="none"), [0.0, 0.0])

    def test_completion_valid_length_stops_at_first_eos(self) -> None:
        stop = {0, 9}
        self.assertEqual(GG.completion_valid_length([5, 6, 9, 0, 0], stop), 3)
        self.assertEqual(GG.completion_valid_length([5, 6, 7], stop), 3)
        self.assertEqual(GG.completion_valid_length([9, 0, 0], stop), 1)

    def test_aggregate_logp_ignores_padding(self) -> None:
        logp = [-1.0, -2.0, -3.0, -50.0, -50.0]  # last two are post-EOS padding
        self.assertAlmostEqual(GG.aggregate_logp(logp, 3, "seq-mean", 20), -2.0)
        self.assertAlmostEqual(GG.aggregate_logp(logp, 3, "token-sum", 20), -6.0 / 20)

    def test_parse_jedi_xywh_box(self) -> None:
        b1 = GG.parse_jedi_xywh_box("640, 360, 128, 72", 1280, 720)
        self.assertIsNotNone(b1)
        assert b1 is not None
        self.assertAlmostEqual(b1[0], 0.5, places=4)
        self.assertAlmostEqual(b1[1], 0.5, places=4)
        self.assertAlmostEqual(b1[2], 0.6, places=4)
        self.assertAlmostEqual(b1[3], 0.6, places=4)
        b2 = GG.parse_jedi_xywh_box("(100.0, 200.0, 50.0, 40.0)", 1000, 1000)
        self.assertEqual(b2, (0.1, 0.2, 0.15, 0.24))
        self.assertIsNone(GG.parse_jedi_xywh_box("invalid", 1280, 720))

    def test_unanimous_groups(self) -> None:
        self.assertTrue(GG.unanimous([1, 1, 1]))
        self.assertTrue(GG.unanimous([0, 0]))
        self.assertFalse(GG.unanimous([0, 1, 0]))
        self.assertFalse(GG.unanimous([]))

    def test_filter_rollout_group_glm5_hygiene(self) -> None:
        # 3 of 4 valid (> 50%): keep and pad to 4
        rollouts = [
            {"id": 0, "valid": True, "reward": 1.0},
            {"id": 1, "valid": False, "reward": 0.0},
            {"id": 2, "valid": True, "reward": 0.2},
            {"id": 3, "valid": True, "reward": 0.5},
        ]
        kept = GG.filter_rollout_group(rollouts, group_size=4)
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertEqual(len(kept), 4)
        self.assertTrue(all(r["valid"] for r in kept))
        self.assertTrue(kept[-1].get("_padded"))

        # 2 of 4 valid (== 50%, not strictly greater): drop whole group
        half_crashed = [
            {"id": 0, "valid": True},
            {"id": 1, "valid": False},
            {"id": 2, "valid": True},
            {"id": 3, "valid": True, "stale": True},
        ]
        self.assertIsNone(GG.filter_rollout_group(half_crashed, group_size=4))

    def test_token_importance_mask_and_masked_aggregate(self) -> None:
        import importlib.util
        import math

        # ratio = exp(0) = 1.0 (keep), exp(0.1) ~= 1.105 (keep), exp(0.5) ~= 1.65 (drop), exp(-0.5) ~= 0.61 (drop)
        lp_pi = [-1.0, -1.9, -0.5, -2.5]
        lp_ro = [-1.0, -2.0, -1.0, -2.0]
        mask = GG.token_importance_mask(lp_pi, lp_ro, clip_eps=0.2)
        self.assertEqual(mask, [1.0, 1.0, 0.0, 0.0])
        agg = GG.masked_aggregate_logp(lp_pi, 4, "seq-mean", 20, logp_rollout=lp_ro, clip_eps=0.2)
        self.assertAlmostEqual(agg, (-1.0 + -1.9) / 2.0, places=5)
        self.assertGreater(math.exp(0.1), 1.0)

        if importlib.util.find_spec("torch") is not None:
            import torch

            t_pi = torch.tensor(lp_pi)
            t_ro = torch.tensor(lp_ro)
            t_mask = GG.token_importance_mask(t_pi, t_ro, clip_eps=0.2)
            self.assertEqual(t_mask.tolist(), [1.0, 1.0, 0.0, 0.0])
            t_agg = GG.masked_aggregate_logp(t_pi, 4, "token-sum", 10, logp_rollout=t_ro, clip_eps=0.2)
            self.assertAlmostEqual(float(t_agg), (-1.0 + -1.9) / 10.0, places=5)

    def test_rows_jsonl_reads_views_and_refuses_eval_trees(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "train.jsonl"
            p.write_text(json.dumps({"image": "/x.png", "instruction": "Save", "bbox": [0, 0, 0.1, 0.1],
                                     "view": [0, 0, 512, 332]}) + "\n")
            rows = GG.load_rows_jsonl(p)
            self.assertEqual(rows[0]["bbox"], (0, 0, 0.1, 0.1))
            self.assertEqual(rows[0]["view"], [0, 0, 512, 332])
            (pathlib.Path(d) / "EVAL_ONLY").write_text("")
            with self.assertRaises(SystemExit):
                GG.load_rows_jsonl(p)

    def test_lr_multiplier_warmup_and_cosine(self) -> None:
        self.assertAlmostEqual(GG.lr_multiplier(0, 100, warmup_steps=0, min_lr_ratio=1.0), 1.0)
        self.assertAlmostEqual(GG.lr_multiplier(0, 100, warmup_steps=5, min_lr_ratio=0.2), 0.2)
        self.assertAlmostEqual(GG.lr_multiplier(4, 100, warmup_steps=5, min_lr_ratio=0.2), 1.0)
        self.assertAlmostEqual(GG.lr_multiplier(5, 100, warmup_steps=5, min_lr_ratio=0.2), 1.0)
        self.assertAlmostEqual(GG.lr_multiplier(100, 100, warmup_steps=5, min_lr_ratio=0.2), 0.2)

    def test_adapter_ema_smooths_and_copies(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        p = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
        named = [("lora.weight", p)]
        ema = GG.AdapterEMA(named, decay=0.9)
        with torch.no_grad():
            p.copy_(torch.tensor([2.0, 2.0]))
        ema.step(named)
        # d = min(0.9, 2/9) = 2/9 -> shadow = 2/9 * 1 + 7/9 * 2 = 16/9
        self.assertAlmostEqual(float(ema.shadow["lora.weight"][0]), 16.0 / 9.0, places=5)
        with torch.no_grad():
            p.copy_(torch.tensor([5.0, 5.0]))
        ema.copy_to(named)
        self.assertAlmostEqual(float(p.detach()[0]), 16.0 / 9.0, places=5)


if __name__ == "__main__":
    unittest.main()
