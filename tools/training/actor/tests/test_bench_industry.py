"""Unit tests for tools/training/actor/bench_industry.py."""
from __future__ import annotations

import io
import pathlib
import sys
import unittest

from PIL import Image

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

    def test_ground_cascade_v2_helpers(self):
        from PIL import Image
        self.assertIs(BI.parse_yes_no("YES."), True)
        self.assertIs(BI.parse_yes_no("No, that is the wrong icon"), False)
        self.assertIsNone(BI.parse_yes_no("maybe"))
        tiles = BI.quadrant_tiles(3840, 2160, overlap=0.15)
        self.assertEqual(len(tiles), 4)
        # All 4 corners covered and tiles overlap at center
        self.assertEqual(tiles[0][:2], (0, 0))
        self.assertEqual(tiles[3][2:], (3840, 2160))
        self.assertGreater(tiles[0][2], tiles[1][0])
        self.assertGreater(tiles[0][3], tiles[2][1])
        im = Image.new("RGB", (1920, 1080), (30, 30, 30))
        crop = BI.draw_crosshair_crop(im, (960.0, 540.0), crop_size=448)
        self.assertEqual(crop.size, (448, 448))
        # Red crosshair ring pixels drawn near center
        self.assertGreater(crop.getpixel((224 + 14, 224))[0], 200)

    def test_engine_backend_runs_the_cascade_itself(self):
        class Engine:
            def ground(self, im, instr, crop_zoom, cascade_tight, agree):
                return {"ok": instr != "gone", "x": 5.0, "y": 5.0, "stages": 3, "ms": 1.0, "resize_ms": 0.1, "recv_ms": 0.1, "calls": []}
        buf = io.BytesIO()
        Image.new("RGB", (40, 30)).save(buf, format="PNG")
        items = [{"image_bytes": buf.getvalue(), "instruction": i, "bbox": [0, 0, 9, 9], "group": "g"} for i in ("here", "gone")]
        r = BI.run_suite("t", items, Engine(), crop_zoom=1024, cascade_tight=512)
        self.assertEqual((r["accuracy"], r["unparsed"], r["stage3_triggered"]), (0.5, 1, 2))
        self.assertIn("ms", r["items"][0])


if __name__ == "__main__":
    unittest.main()
