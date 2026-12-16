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


if __name__ == "__main__":
    unittest.main()
