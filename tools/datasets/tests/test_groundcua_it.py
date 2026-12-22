"""Unit tests for tools/datasets/groundcua_it.py (synthetic images; numpy + pillow only)."""
from __future__ import annotations

import pathlib
import random
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import groundcua_it as G  # noqa: E402


def screen(seed: int, size: tuple[int, int] = (640, 360)) -> Image.Image:
    a = np.random.default_rng(seed).integers(0, 255, (9, 16), dtype=np.uint8)
    return Image.fromarray(a).resize(size, Image.Resampling.BICUBIC).convert("RGB")


class GroundcuaItTests(unittest.TestCase):
    def test_dhash_finds_a_rescaled_copy_and_not_another_screen(self) -> None:
        refs = np.stack([G.dhash(screen(1)), G.dhash(screen(2))])
        self.assertLessEqual(G.min_hamming(G.dhash(screen(2, (1280, 720))), refs), 10)
        self.assertGreater(G.min_hamming(G.dhash(screen(3)), refs), 40)
        self.assertEqual(G.min_hamming(G.dhash(screen(3)), np.zeros((0, 4), np.uint64)), 256)

    def test_norm_box_rejects_degenerate_and_huge(self) -> None:
        self.assertEqual(G.norm_box([100, 50, 200, 100], 1000, 500), [0.1, 0.1, 0.2, 0.2])
        self.assertIsNone(G.norm_box([10, 10, 11, 40], 1000, 500))
        self.assertIsNone(G.norm_box([0, 0, 900, 400], 1000, 500))

    def test_box_at_picks_the_smallest_element(self) -> None:
        els = [{"bbox": [0, 0, 100, 100]}, {"bbox": [40, 40, 60, 60]}, {"bbox": [200, 200, 210, 210]}]
        self.assertEqual(G.box_at([50, 50], els), [40, 40, 60, 60])
        self.assertIsNone(G.box_at([150, 150], els))

    def test_crop_view_keeps_the_target_and_its_place(self) -> None:
        rng = random.Random(0)
        box = [0.9, 0.9, 0.95, 0.93]
        for cw in G.CROP_WIDTHS * 20:
            view, b = G.crop_view(box, 1920, 1080, cw, rng)
            self.assertEqual((view[2] - view[0], view[3] - view[1]), (cw, int(cw * 0.65)))
            self.assertTrue(0 <= view[0] and view[2] <= 1920 and 0 <= view[1] and view[3] <= 1080)
            self.assertAlmostEqual(view[0] + b[0] * cw, 0.9 * 1920, places=3)
            self.assertAlmostEqual(view[1] + b[3] * int(cw * 0.65), 0.93 * 1080, places=3)
        self.assertIsNone(G.crop_view([0.1, 0.1, 0.9, 0.15], 1920, 1080, 512, rng))   # wider than the window

    def test_pick_balances_apps_and_never_reuses_a_screen(self) -> None:
        rows = [{"id": f"a{i}", "platform": "A"} for i in range(50)] + [{"id": f"b{i}", "platform": "B"} for i in range(3)]
        used = {"b0"}
        got = G.pick(rows, 10, used, random.Random(0))
        self.assertEqual(len({r["id"] for r in got}), 10)
        self.assertEqual(sum(r["platform"] == "B" for r in got), 2)
        self.assertNotIn("b0", [r["id"] for r in got])


if __name__ == "__main__":
    unittest.main()
