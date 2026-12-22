#!/usr/bin/env python3
"""pack_screen_dataset.py: held-out screens and their near-duplicates never reach the training rows; boxes follow the resize."""
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pack_screen_dataset as P  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def picture(seed: int, w: int = 2356, h: int = 1200) -> Image.Image:
    a = np.random.default_rng(seed).integers(0, 255, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(a).resize((w, h), Image.Resampling.NEAREST)


class Pack(unittest.TestCase):
    def test_pack(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)

            def name(tag: str, lo: float) -> str:            # a file name on the wanted side of the hash split
                return next(str(d / f"{tag}{i}.png") for i in range(5000) if lo <= P.bucket(str(d / f"{tag}{i}.png")) < (0.04 if lo == 0 else 1))
            held, twin, own = name("held", 0), name("twin", 0.06), name("own", 0.06)
            picture(1).save(held)
            picture(1, 1178, 600).save(twin)                  # same screen, other size
            picture(2).save(own)
            row = lambda p, w, h: {"image": p, "width": w, "height": h, "boxes": [[100, 200, 300, 400, 0, "secret"]]}  # noqa: E731
            (d / "all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (row(held, 2356, 1200), row(twin, 1178, 600), row(own, 2356, 1200))))
            (d / "val.jsonl").write_text(json.dumps(row(held, 2356, 1200)) + "\n")
            P.main(["--data", str(d / "all.jsonl"), "--held-out", str(d / "val.jsonl"), "--out", str(d / "o"), "--workers", "1"])
            st = json.loads((d / "o/stats.json").read_text())
            self.assertEqual((st["same_image_dropped"], st["near_duplicate_dropped"], st["train"] + st["dev"]), (1, 1, 1))
            r = json.loads(((d / "o/train.jsonl").read_text() or (d / "o/dev.jsonl").read_text()))
            self.assertEqual((r["width"], r["height"], r["boxes"]), (1178, 600, [[50, 100, 150, 200, 0, ""]]))
            with tarfile.open(d / "o/imgs.tar") as t:
                self.assertEqual(t.getnames(), [r["image"]])


if __name__ == "__main__":
    unittest.main()
