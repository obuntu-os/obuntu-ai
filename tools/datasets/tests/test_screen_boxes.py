"""screen_boxes: role mapping, box cleaning, and the evaluation-data guard."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import screen_boxes as sb  # noqa: E402


class ScreenBoxes(unittest.TestCase):
    def test_roles_map_to_classes(self):
        C = sb.CLASSES
        self.assertEqual(C[sb.cls_of("push button")], "button")
        self.assertEqual(C[sb.cls_of("Push_Button")], "button")
        self.assertEqual(C[sb.cls_of("check-box")], "toggle")
        self.assertEqual(C[sb.cls_of("menu item")], "list_item")
        self.assertEqual(C[sb.cls_of("something-unknown")], "other")

    def test_groundcua_uncategorised(self):
        C = sb.CLASSES
        self.assertEqual(C[sb.groundcua_class("", [0, 0, 80, 20], "Open file")], "text")
        self.assertEqual(C[sb.groundcua_class("", [0, 0, 24, 24], "")], "icon")
        self.assertEqual(C[sb.groundcua_class("", [0, 0, 300, 200], "")], "other")
        self.assertEqual(C[sb.groundcua_class("Button", [0, 0, 24, 24], "")], "button")

    def test_box_cleaning(self):
        self.assertEqual(sb.ok_box([-5, -5, 20, 20], 100, 100), [0, 0, 20, 20])   # clipped
        self.assertIsNone(sb.ok_box([10, 10, 12, 40], 100, 100))                 # too thin
        self.assertIsNone(sb.ok_box([0, 0, 90, 90], 100, 100))                   # whole window, not an element
        self.assertEqual(sb.text_of("  Save \n as  "), "Save as")

    def test_obuntu_capture_merges_and_dedups(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            rows = [{"image": "s1.png", "width": 200, "height": 100, "theme": "dark",
                     "target": {"bbox": [10, 10, 60, 30], "role": "push button", "name": "OK"}},
                    {"image": "s1.png", "width": 200, "height": 100, "theme": "dark",
                     "target": {"bbox": [10, 10, 60, 30], "role": "push button", "name": "OK"}},
                    {"image": "s1.png", "width": 200, "height": 100, "theme": "dark",
                     "target": {"bbox": [70, 10, 150, 30], "role": "text", "name": "Name"}}]
            (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = list(sb.obuntu(d))
            self.assertEqual(len(out), 1)
            self.assertEqual(len(out[0]["boxes"]), 2)

    def test_refuses_eval_only(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "records.jsonl").write_text("")
            (d / "EVAL_ONLY").write_text("x")
            with self.assertRaises(SystemExit):
                list(sb.obuntu(d))


if __name__ == "__main__":
    unittest.main()
