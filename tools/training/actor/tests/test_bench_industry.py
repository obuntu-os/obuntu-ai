"""Unit tests for tools/training/actor/bench_industry.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import bench_industry as BI  # noqa: E402


class BenchIndustryTests(unittest.TestCase):
    def test_parse_point_1000(self):
        self.assertEqual(BI.parse_point_1000("(500, 250)", 1920, 1080), (960.0, 270.0))
        self.assertEqual(BI.parse_point_1000('{"x": 200, "y": 800}', 1000, 1000), (200.0, 800.0))
        self.assertIsNone(BI.parse_point_1000("no coordinates here", 1920, 1080))

    def test_bbox_and_polygon_hit(self):
        self.assertTrue(BI.point_in_bbox((50.0, 50.0), [10.0, 10.0, 100.0, 100.0]))
        self.assertFalse(BI.point_in_bbox((5.0, 50.0), [10.0, 10.0, 100.0, 100.0]))
        sq = [0.0, 0.0, 100.0, 0.0, 100.0, 100.0, 0.0, 100.0]
        self.assertTrue(BI.point_in_polygon((50.0, 50.0), sq))
        self.assertFalse(BI.point_in_polygon((150.0, 50.0), sq))

    def test_crop_box_around(self):
        self.assertEqual(BI.crop_box_around((100.0, 50.0), 3840, 2160, 1024, 666), (0, 0, 1024, 666))
        self.assertEqual(BI.crop_box_around((3800.0, 2100.0), 3840, 2160, 1024, 666), (2816, 1494, 3840, 2160))
        x0, y0, x1, y1 = BI.crop_box_around((1920.0, 1080.0), 3840, 2160, 1024, 666)
        self.assertEqual((x1 - x0, y1 - y0), (1024, 666))

    def test_needs_tight_refinement(self):
        box = (1000, 600, 2024, 1266)
        # Tight agreement near center of crop -> no Stage-3 needed
        self.assertFalse(BI.needs_tight_refinement((1500.0, 900.0), (1510.0, 905.0), box, 3840, 2160))
        # Large shift between Stage-1 and Stage-2 -> trigger Stage-3
        self.assertTrue(BI.needs_tight_refinement((1500.0, 900.0), (1700.0, 900.0), box, 3840, 2160))
        # Close to crop border (not image border) -> trigger Stage-3 re-centering
        self.assertTrue(BI.needs_tight_refinement((1050.0, 900.0), (1040.0, 900.0), box, 3840, 2160))
        # Close to actual image edge (x=0) -> clamped, no spurious trigger when points agree
        self.assertFalse(BI.needs_tight_refinement((40.0, 50.0), (45.0, 52.0), (0, 0, 1024, 666), 3840, 2160))


if __name__ == "__main__":
    unittest.main()
