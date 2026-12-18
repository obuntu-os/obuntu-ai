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


if __name__ == "__main__":
    unittest.main()
