"""pack_grounder_dataset: held-out apps never train, val copied byte-for-byte, base GroundCUA replaced."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pack_grounder_dataset as P  # noqa: E402


def _png(path: pathlib.Path, w: int = 200, h: int = 100) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (10, 20, 30)).save(path)


def _tar(path: pathlib.Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


class PackGrounderTests(unittest.TestCase):
    def test_screen_pairs_dedupes_clips_and_normalises(self) -> None:
        els = [{"text": "Save file", "bbox": [10, 10, 50, 30]}, {"text": "save FILE", "bbox": [0, 0, 5, 5]},
               {"text": "x", "bbox": [0, 0, 10, 10]}, {"text": "Edge", "bbox": [190, 90, 260, 140]},
               {"text": "tiny", "bbox": [5, 5, 6, 6]}]
        pairs = P.screen_pairs(els, 200, 100, 14)
        got = dict((t, b) for t, b in pairs)
        self.assertEqual(sorted(got), ["Edge", "Save file"])
        self.assertEqual(got["Save file"], [0.05, 0.1, 0.25, 0.3])
        self.assertEqual(got["Edge"], [0.95, 0.9, 1.0, 1.0])

    def test_screen_pairs_sample_matches_the_length_mix(self) -> None:
        # 3 long descriptions and 27 short labels: a cap of 10 must not keep only the long ones
        els = [{"text": f"A long description of control number {i} and what it does", "bbox": [i, 0, i + 5, 5]}
               for i in range(3)] + [{"text": f"b{i}", "bbox": [i * 6, 10, i * 6 + 5, 15]} for i in range(27)]
        pairs = P.screen_pairs(els, 200, 100, 10)
        self.assertEqual(len(pairs), 10)
        self.assertLessEqual(sum(len(t) > 20 for t, _ in pairs), 3)
        self.assertGreaterEqual(sum(len(t) <= 3 for t, _ in pairs), 7)
        self.assertEqual(pairs, P.screen_pairs(els, 200, 100, 10))  # deterministic
        first = P.screen_pairs(els, 200, 100, 30)[:10]  # a prefix of the full list is a fair sample too
        self.assertGreaterEqual(sum(len(t) <= 3 for t, _ in first), 7)

    def test_pack_keeps_val_and_never_trains_on_held_out_apps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            gcua = td / "GroundCUA"
            for app, sha in (("Nautilus", "a1"), ("GIMP", "b2")):
                _png(gcua / "images" / app / f"{sha}.png")
                (gcua / "data" / app).mkdir(parents=True, exist_ok=True)
                (gcua / "data" / app / f"{sha}.json").write_text(json.dumps(
                    [{"text": f"{app} button", "bbox": [10, 10, 60, 40]}]))
            base_manifest = {
                "train": [{"img": "imgs/000001.jpg", "app": "osatlas/linux", "pairs": [["ok", [0, 0, .5, .5]]]},
                          {"img": "imgs/000002.jpg", "app": "groundcua/Nautilus", "pairs": [["old", [0, 0, .5, .5]]]}],
                "val": [{"img": "imgs/000003.jpg", "app": "groundcua/GIMP", "pairs": [["brush", [0, 0, .1, .1]]]}],
            }
            base = td / "base.tar.gz"
            _tar(base, {"manifest.json": json.dumps(base_manifest).encode(),
                        "imgs/000001.jpg": b"OSATLAS", "imgs/000002.jpg": b"OLDGCUA", "imgs/000003.jpg": b"VALJPG"})
            out = td / "new.tar.gz"
            self.assertEqual(P.main(["--groundcua", str(gcua), "--base-archive", str(base), "--out", str(out),
                                     "--workers", "1"]), 0)
            with tarfile.open(out) as tf:
                m = json.load(tf.extractfile("manifest.json"))
                self.assertEqual(m["val"][0]["pairs"], [["brush", [0, 0, .1, .1]]])
                self.assertEqual(tf.extractfile(m["val"][0]["img"]).read(), b"VALJPG")
                apps = sorted(r["app"] for r in m["train"])
                self.assertEqual(apps, ["groundcua/Nautilus", "osatlas/linux"])   # GIMP held out, old GroundCUA replaced
                new = next(r for r in m["train"] if r["app"] == "groundcua/Nautilus")
                self.assertEqual(new["pairs"][0][0], "Nautilus button")

    def test_refuses_eval_only_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (pathlib.Path(td) / ".EVAL_ONLY").write_text("")
            with self.assertRaises(SystemExit):
                P.refuse_eval_tree(pathlib.Path(td))


if __name__ == "__main__":
    unittest.main()
