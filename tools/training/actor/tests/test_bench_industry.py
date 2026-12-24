"""Unit tests for tools/training/actor/bench_industry.py."""
from __future__ import annotations

import io
import pathlib
import sys
import math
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



class ConfidenceStagesTests(unittest.TestCase):
    def test_digit_confidence_and_medoid(self):
        toks = [{"token": "(", "logprob": 0.0}, {"token": "41", "logprob": math.log(0.9)},
                {"token": ",", "logprob": math.log(0.1)}, {"token": "7", "logprob": math.log(0.5)}]
        self.assertAlmostEqual(BI.digit_confidence(toks), 0.5)
        self.assertEqual(BI.digit_confidence([]), 1.0)
        self.assertEqual(BI.medoid([(0, 0), (10, 10), (11, 10), (12, 11)]), (11, 10))

    def test_micro_and_vote_run_only_for_unsure_answers(self):
        class Fake(BI.ServerBackend):
            def __init__(self, conf):
                super().__init__("http://unused")
                self.conf, self.calls = conf, 0

            def predict_scored(self, im, instruction, prompt_tmpl=BI.PROMPT_TMPL, crop=False, temperature=0.0, seed=0):
                self.calls += 1
                return "(500, 500)", self.conf

        im = BI.Image.new("RGB", (2000, 1200))
        buf = BI.io.BytesIO()
        im.save(buf, format="PNG")
        item = {"image_bytes": buf.getvalue(), "instruction": "OK", "bbox": [990, 590, 1010, 610], "group": "x"}
        kw = dict(crop_zoom=1024, cascade_tight=512, micro=256, micro_conf=0.6, vote=3, vote_conf=0.6, log_every=10)
        sure, unsure = Fake(0.95), Fake(0.3)
        r1 = BI.run_suite("t", [item], sure, **kw)
        r2 = BI.run_suite("t", [item], unsure, **kw)
        self.assertEqual((r1["micro_triggered"], r1["vote_triggered"], sure.calls), (0, 0, 2))
        self.assertEqual((r2["micro_triggered"], r2["vote_triggered"], unsure.calls), (1, 1, 6))
        self.assertEqual((r1["items"][0]["hit"], r2["items"][0]["hit"]), (1, 1))
        self.assertEqual(r2["items"][0]["conf1"], 0.3)

if __name__ == "__main__":
    unittest.main()


class RetryTests(unittest.TestCase):
    def test_stall_is_retried_and_http_error_is_not(self):
        import urllib.error

        calls = []

        class Reply(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def stall_once(req, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise TimeoutError("timed out")
            return Reply(b'{"ok": 1}')

        self.assertEqual(BI.post_json_retry("http://x", b"{}", wait_s=0, opener=stall_once), {"ok": 1})
        self.assertEqual(len(calls), 2)

        def always_stall(req, timeout):
            raise TimeoutError("timed out")

        with self.assertRaises(TimeoutError):
            BI.post_json_retry("http://x", b"{}", wait_s=0, attempts=2, opener=always_stall)

        def bad_request(req, timeout):
            calls.append("http")
            raise urllib.error.HTTPError("http://x", 400, "bad", {}, None)

        calls.clear()
        with self.assertRaises(urllib.error.HTTPError):
            BI.post_json_retry("http://x", b"{}", wait_s=0, opener=bad_request)
        self.assertEqual(calls, ["http"])


class StrictOfficialTests(unittest.TestCase):
    def test_polygon_takes_precedence_over_mimo_bbox(self):
        # Diamond polygon inside [0,0,100,100]; corner (5,5) is inside mimo_bbox but OUTSIDE the polygon.
        poly = [50.0, 0.0, 100.0, 50.0, 50.0, 100.0, 0.0, 50.0]
        parsed = BI._parse_osworld_g_box("polygon", poly, mb=[0.0, 0.0, 100.0, 100.0])
        assert parsed is not None
        bbox, got_poly, is_ref = parsed
        self.assertFalse(is_ref)
        self.assertEqual(got_poly, poly)
        item = {"bbox": bbox, "polygon": got_poly, "refusal": is_ref}
        self.assertTrue(BI.hit_target((50.0, 50.0), item))
        self.assertFalse(BI.hit_target((5.0, 5.0), item))

    def test_official_osworld_g_refusal_scoring(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "official" / "images").mkdir(parents=True)
            Image.new("RGB", (100, 100)).save(root / "official" / "images" / "a.png")
            rows = [
                {"id": "1", "image_path": "a.png", "instruction": "click ok", "box_type": "bbox", "box_coordinates": [40, 40, 20, 20], "GUI_types": ["Button"]},
                {"id": "2", "image_path": "a.png", "instruction": "missing item", "box_type": "refusal", "box_coordinates": [0, 0, 0, 0], "GUI_types": ["Label"]},
            ]
            (root / "official" / "OSWorld-G.json").write_text(json.dumps(rows), encoding="utf-8")
            items = BI.load_osworld_g(root, include_refusal=True)
            self.assertEqual(len(items), 2)
            self.assertEqual([it["split"] for it in items], ["bbox", "refusal"])
            # Clicking on a refusal item is a strict miss; refusing (pt=None) is a hit and not unparsed
            self.assertFalse(BI.hit_target((50.0, 50.0), items[1]))
            self.assertTrue(BI.hit_target(None, items[1]))

            class RefusingBackend:
                def predict(self, im, instr, **kw):
                    return "none" if "missing" in instr else "(500, 500)"

            res = BI.run_suite("osworld-g", items, RefusingBackend())
            self.assertEqual(res["n"], 2)
            self.assertEqual(res["accuracy"], 1.0)
            self.assertEqual(res["unparsed"], 0)
            self.assertEqual(res["by_split"]["refusal"], [1.0, 1])
