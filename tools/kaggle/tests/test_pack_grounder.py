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
                                     "--workers", "1", "--max-val-shift", "1.0"]), 0)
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


class MixReportTests(unittest.TestCase):
    BOX = [0.1, 0.1, 0.2, 0.2]

    def _man(self, train_texts: list[list[str]], val_texts: list[str], app: str = "groundcua/Files") -> dict:
        return {"train": [{"img": f"imgs/{i}.jpg", "app": app, "pairs": [[t, self.BOX] for t in texts]}
                          for i, texts in enumerate(train_texts)],
                "val": [{"img": "imgs/v.jpg", "app": "groundcua/GIMP", "pairs": [[t, self.BOX] for t in val_texts]}]}

    def test_length_buckets_and_sources(self) -> None:
        self.assertEqual([P.length_bucket(t) for t in ("Save", "Save as", "Open a file", "a b c d e", "x " * 12)],
                         ["1", "2", "3-4", "5-8", "9+"])
        self.assertEqual(P.source_of("groundcua/Inkscape"), "groundcua")
        self.assertEqual(P.source_of("osatlas/linux"), "osatlas")
        self.assertEqual(P.source_of(""), "unknown")

    def test_report_applies_the_trainer_cap_and_shares_sum_to_one(self) -> None:
        man = self._man([["Save", "Open", "a long label of many words here"]], ["Save"])
        man["train"].append({"img": "imgs/j.jpg", "app": "jedi/os_layout", "pairs": [["Close", self.BOX]]})
        rep = P.mix_report(man, train_pairs=2)  # the third (long) label is past the cap
        self.assertEqual(rep["train_pairs"], 3)
        self.assertEqual(rep["train_label_words"]["1"], 1.0)
        self.assertAlmostEqual(sum(rep["train_label_words"].values()), 1.0, places=3)
        self.assertEqual(rep["source_pair_share"], {"groundcua": 0.6667, "jedi": 0.3333})
        self.assertEqual(rep["train_vs_val_length_tv"], 0.0)
        self.assertEqual(P.mix_report(man, train_pairs=0)["train_pairs"], 4)  # 0 = no cap

    def test_tv_distance(self) -> None:
        self.assertEqual(P.tv_distance({"a": 1.0}, {"a": 1.0}), 0.0)
        self.assertEqual(P.tv_distance({"a": 1.0}, {"b": 1.0}), 1.0)
        self.assertEqual(P.tv_distance({"a": 0.5, "b": 0.5}, {"a": 1.0}), 0.5)

    def test_cli_fails_a_pack_whose_train_lengths_drift_from_val(self) -> None:
        long = "a label that is much longer than any val label"
        with tempfile.TemporaryDirectory() as td:
            good, bad = pathlib.Path(td) / "good.json", pathlib.Path(td) / "bad.json"
            good.write_text(json.dumps(self._man([["Save", "Open"]], ["Save", "Close"])))
            bad.write_text(json.dumps(self._man([[long, long]], ["Save", "Close"])))
            _tar(pathlib.Path(td) / "bad.tar.gz", {"imgs/0.jpg": b"x", "manifest.json": bad.read_bytes()})
            out = io.StringIO()
            import contextlib
            with contextlib.redirect_stdout(out):
                self.assertEqual(P.main(["--mix-report", str(good)]), 0)
                self.assertEqual(P.main(["--mix-report", str(pathlib.Path(td) / "bad.tar.gz"), "--against", str(good)]), 2)
            self.assertIn("MIX SHIFT", out.getvalue())
            self.assertIn("vs ref: label-length TV 1.000", out.getvalue())


if __name__ == "__main__":
    unittest.main()
