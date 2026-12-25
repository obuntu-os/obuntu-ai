"""OCR recogniser tooling: crop filtering, edit distance/CER, CTC decode, crop split, synthetic renders (no torch, no GPU)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crops  # noqa: E402

try:
    import numpy as np
    from PIL import Image  # noqa: F401
    import evalrec  # noqa: E402
    import synth  # noqa: E402
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


class Crops(unittest.TestCase):
    def test_plausible_single_line(self):
        self.assertTrue(crops.plausible("Save as", 60, 14))
        self.assertTrue(crops.plausible("£9.99", 36, 14))
        self.assertFalse(crops.plausible("", 60, 14))
        self.assertFalse(crops.plausible("horizontal scroll bar descriptions are long", 30, 14))   # too many chars for the width
        self.assertFalse(crops.plausible("Hi", 400, 14))                                           # far too wide for 2 chars
        self.assertFalse(crops.plausible("日本語", 40, 14))                                         # outside the charset
        self.assertFalse(crops.plausible("x" * 60, 900, 14))                                       # longer than a line label

    def test_split_is_deterministic_and_about_four_percent(self):
        paths = [f"/img/{i}.png" for i in range(4000)]
        v = [crops.is_val(p) for p in paths]
        self.assertEqual(v, [crops.is_val(p) for p in paths])
        self.assertTrue(0.02 < sum(v) / len(v) < 0.06)


@unittest.skipUnless(HAVE, "numpy/Pillow not installed")
class Eval(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(evalrec.edit("kitten", "sitting"), 3)
        self.assertEqual(evalrec.edit("", "abc"), 3)
        self.assertEqual(evalrec.edit("same", "same"), 0)

    def test_ctc_greedy_and_score(self):
        lg = np.full((6, 4), -5.0, np.float32)
        for t, i in enumerate([1, 1, 0, 1, 2, 0]):
            lg[t, i] = 5.0
        self.assertEqual(evalrec.ctc_greedy(lg, ["a", "b", "c"]), "aab")
        rows = [(None, "Aab", "x"), (None, "zz", "y")]
        s = evalrec.score(rows, ["aab", "zx"])
        self.assertEqual(s["word_acc_ci"], 0.5)
        self.assertAlmostEqual(s["cer_ci"], 1 / 5)

    def test_synth_renders_labelled_crops(self):
        s = synth.Synth(vocab=["colour", "organise"], labels=["Settings"], seed=3)
        for _ in range(12):
            a, t = s.sample()
            self.assertEqual(a.shape[0], synth.H)
            self.assertTrue(4 <= a.shape[1] <= synth.MAXW)
            self.assertTrue(t and all(c in crops.CHARSET for c in t), t)

    def test_synth_emits_ui_paths_and_punctuation(self):
        s = synth.Synth(vocab=["colour", "organise", "settings"], labels=["Settings"], seed=11)
        texts = [s.text() for _ in range(200)]
        self.assertTrue(any("/" in t or t.startswith("~") for t in texts), texts[:8])
        self.assertTrue(any(any(c in t for c in ".:%") for t in texts))
        self.assertTrue(any("Ctrl" in t or "+" in t for t in texts))


@unittest.skipUnless(HAVE, "numpy/Pillow not installed")
class Mine(unittest.TestCase):
    def test_deny_and_eval_only(self):
        import tempfile
        import mine_crops
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            (p / ".EVAL_ONLY").write_text("1")
            self.assertTrue(mine_crops._eval_only(str(p / "x.json")))
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            (p / "EVAL_ONLY").write_text("1")
            self.assertTrue(mine_crops._eval_only(str(p / "x.json")))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                mine_crops.load_deny([str(pathlib.Path(d) / "missing")])
            with self.assertRaises(SystemExit):
                mine_crops.load_deny([d])
        a = np.zeros((32, 10), np.uint8)
        self.assertEqual(len(mine_crops.crop_hash(a)), 40)

    def test_write_shards_replaces_stale_files(self):
        import tempfile
        import mine_crops
        a = np.zeros((32, 10), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            mine_crops.write_shards([(a, "a", "s1"), (a, "b", "s2")], out, shard_size=1)
            self.assertEqual(len(list(out.glob("*.pkl"))), 2)
            mine_crops.write_shards([(a, "a", "s1")], out, shard_size=1)
            self.assertEqual(len(list(out.glob("*.pkl"))), 1)

    def test_split_refuses_missing_or_empty_input(self):
        import argparse
        import tempfile
        import mine_crops
        a = np.zeros((32, 10), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            fit, dev = p / "fit", p / "dev"
            mine_crops.write_shards([(a, "keep", "s1")], fit, shard_size=1)
            for bad in (p / "missing", p / "empty"):
                if bad.name == "empty":
                    bad.mkdir()
                ns = argparse.Namespace(src=str(bad), fit=str(fit), dev=str(dev),
                                        dev_frac=0.05, calib="", calib_samples=10, seed=42, deny=[])
                with self.assertRaises(SystemExit):
                    mine_crops.cmd_split(ns)
            self.assertEqual(len(list(fit.glob("*.pkl"))), 1)

    def test_interesting_flags(self):
        import mine_crops
        self.assertTrue(mine_crops._interesting("Save as...", 80, 16, {"punct"}))
        self.assertTrue(mine_crops._interesting("~/Documents/notes.txt", 180, 16, {"path"}))
        self.assertFalse(mine_crops._interesting("Save", 40, 16, {"path"}))


if __name__ == "__main__":
    unittest.main()
