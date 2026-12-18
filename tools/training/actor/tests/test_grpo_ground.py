"""Unit tests for tools/training/actor/grpo_ground.py."""
from __future__ import annotations

import pathlib
import sys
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

    def test_group_advantages_normalized_and_constant_zero(self) -> None:
        self.assertEqual(GG.group_advantages([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0])
        adv = GG.group_advantages([1.5, 0.3, 0.3, -0.5])
        self.assertAlmostEqual(sum(adv), 0.0, places=3)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[-1], 0.0)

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


if __name__ == "__main__":
    unittest.main()
