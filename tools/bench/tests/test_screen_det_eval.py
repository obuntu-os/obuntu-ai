#!/usr/bin/env python3
"""screen_det_eval.py: matching rule and paired bootstrap (numpy only)."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import screen_det_eval as E  # noqa: E402


class Eval(unittest.TestCase):
    def test_one_box_per_element(self):
        gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [50, 50, 60, 60]], float)
        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [20, 0, 30, 10], [90, 90, 99, 99]], float)
        self.assertEqual(E.match(boxes, np.array([1, 1, 5, 0]), gt, np.array([1, 2, 3])), (2, 2, 1, 1))
        self.assertEqual(E.match(np.zeros((0, 4)), np.zeros(0), gt, np.zeros(3)), (0, 0, 3, 0))

    def test_bootstrap(self):
        rng = np.random.default_rng(0)
        a = np.stack([rng.integers(20, 40, 300), rng.integers(0, 9, 300), rng.integers(0, 9, 300), np.zeros(300, int)], 1)
        self.assertEqual(E.bootstrap(a, a, 200), (0.0, 0.0, 0.0))
        worse = a + np.array([-2, 0, 2, 0])
        d, lo, hi = E.bootstrap(a, worse, 500)
        self.assertTrue(lo < d < hi < 0)


if __name__ == "__main__":
    unittest.main()
