"""Unit tests for tools/training/actor/synth_spatial_crops.py."""
from __future__ import annotations

import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import synth_spatial_crops as SSC  # noqa: E402


class SynthSpatialCropsTests(unittest.TestCase):
    def test_find_spatial_pairs_right_and_below(self):
        els = [
            {"name": "File", "role": "menu item", "bbox": [10, 10, 50, 30]},
            {"name": "Edit", "role": "menu item", "bbox": [60, 10, 100, 30]},
            {"name": "Save", "role": "button", "bbox": [10, 50, 60, 75]},
        ]
        pairs = SSC.find_spatial_pairs(els, max_pairs=10)
        rels = {(p["anchor"]["name"], p["relation"], p["target"]["name"]) for p in pairs}
        self.assertIn(("File", "right", "Edit"), rels)
        self.assertIn(("Edit", "left", "File"), rels)
        self.assertIn(("File", "below", "Save"), rels)
        self.assertIn(("Save", "above", "File"), rels)

    def test_find_spatial_pairs_skips_duplicate_anchors(self):
        els = [
            {"name": "OK", "role": "button", "bbox": [10, 10, 50, 30]},
            {"name": "OK", "role": "button", "bbox": [10, 200, 50, 220]},
            {"name": "Cancel", "role": "button", "bbox": [70, 10, 120, 30]},
        ]
        pairs = SSC.find_spatial_pairs(els, max_pairs=10)
        anchors = {p["anchor"]["name"] for p in pairs}
        self.assertNotIn("OK", anchors)

    def test_make_jittered_crop_contains_target(self):
        rng = random.Random(7)
        bbox = [1800, 900, 1840, 924]
        res = SSC.make_jittered_crop(bbox, 3840, 2160, 640, 416, rng)
        self.assertIsNotNone(res)
        (x0, y0, x1, y1), (nx, ny) = res
        self.assertEqual((x1 - x0, y1 - y0), (640, 416))
        self.assertTrue(0 <= nx <= 1000 and 0 <= ny <= 1000)
        # Reconstructed center matches bbox center within 2 px
        rx = x0 + (nx / 1000.0) * (x1 - x0)
        ry = y0 + (ny / 1000.0) * (y1 - y0)
        self.assertAlmostEqual(rx, 1820.0, delta=2.0)
        self.assertAlmostEqual(ry, 912.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
