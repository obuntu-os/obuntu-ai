"""grounding_public: GroundCUA / OS-Atlas annotations -> Obuntu grounding records."""
import json
import pathlib
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grounding_public as gp  # noqa: E402


def png(path, w, h):
    raw = b"".join(b"\x00" + b"\x00" * (w * 3) for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class GroundingPublic(unittest.TestCase):
    def test_groundcua(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "data/Gedit").mkdir(parents=True)
            (root / "images/Gedit").mkdir(parents=True)
            png(root / "images/Gedit/abc.png", 200, 100)
            ann = [{"image_path": "Gedit/abc.png", "bbox": [10, 10, 40, 30], "text": "Open", "category": "Button"},
                   {"image_path": "Gedit/abc.png", "bbox": [50, 10, 90, 30], "text": "Save", "category": "Button"},
                   {"image_path": "Gedit/abc.png", "bbox": [100, 10, 130, 30], "text": "Save", "category": "Button"},
                   {"image_path": "Gedit/abc.png", "bbox": [0, 0, 200, 100], "text": "Window", "category": ""},
                   {"image_path": "Gedit/abc.png", "bbox": [1, 1, 3, 3], "text": "x", "category": ""}]
            (root / "data/Gedit/abc.json").write_text(json.dumps(ann))
            import random
            recs = list(gp.groundcua(root, 6, 0, random.Random(1)))
            self.assertEqual([r["target"]["name"] for r in recs], ["Open"])   # dup "Save", whole window, tiny box dropped
            r = recs[0]
            self.assertEqual((r["width"], r["height"], r["target"]["point"], r["license"]), (200, 100, [25, 20], "MIT"))
            self.assertIn("Open", r["instruction"])

    def test_osatlas_relative_boxes(self):
        with tempfile.TemporaryDirectory() as d:
            dd = pathlib.Path(d) / "desktop_domain"
            (dd / "linux_images").mkdir(parents=True)
            png(dd / "linux_images/s1.png", 100, 100)
            (dd / "linux_splited.json").write_text(json.dumps(
                [{"img_filename": "s1.png", "elements": [{"instruction": "Files", "bbox": [0.1, 0.1, 0.3, 0.2]}]}]))
            import random
            recs = list(gp.osatlas(pathlib.Path(d), 6, 0, random.Random(1)))
            self.assertEqual(recs[0]["target"]["bbox"], [10, 10, 30, 20])
            self.assertEqual(recs[0]["license"], "Apache-2.0")


if __name__ == "__main__":
    unittest.main()
