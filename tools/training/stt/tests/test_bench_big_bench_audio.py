"""Unit tests for tools/training/stt/bench_big_bench_audio.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import bench_big_bench_audio as BBA  # noqa: E402


class BigBenchAudioTests(unittest.TestCase):
    def test_extract_formal_fallacies(self):
        self.assertEqual(BBA.extract_answer("<think>check premises</think>\nFINAL: invalid", "formal_fallacies"), "invalid")
        self.assertEqual(BBA.extract_answer("The argument is valid.", "formal_fallacies"), "valid")

    def test_extract_yes_no(self):
        self.assertEqual(BBA.extract_answer("Step 1... FINAL: Yes", "navigate"), "yes")
        self.assertEqual(BBA.extract_answer("Therefore, No, he does not tell the truth.", "web_of_lies"), "no")

    def test_extract_object_counting(self):
        self.assertEqual(BBA.extract_answer("<think>3+5=8</think>\nFINAL: 8", "object_counting"), "8")
        self.assertEqual(BBA.extract_answer("There are seven items in total.", "object_counting"), "7")

    def test_normalize_gold(self):
        self.assertEqual(BBA.normalize_gold("Yes", "navigate"), "yes")
        self.assertEqual(BBA.normalize_gold("11", "object_counting"), "11")


if __name__ == "__main__":
    unittest.main()
