#!/usr/bin/env python3
"""The opt-in intent-kinds weight of the Kaggle actor-lite runner (no torch, no GPU: only the data mixing)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import actor_text_lite_train as T  # noqa: E402


class IntentKindsWeightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.base = [{"system": "s", "user": f"u{i}", "answer": "{}"} for i in range(10)]
        self.extra = [{"system": "s", "user": f"x{i}", "answer": "{}", "src": "intent_kinds/set"} for i in range(40)]
        self.path = self.root / "train" / "intent_kinds_actor.jsonl"
        self.path.parent.mkdir()
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.extra))

    def tearDown(self):
        self.tmp.cleanup()

    def test_off_by_default(self):
        self.assertEqual(T.INTENT_KINDS_WEIGHT, 0.0)
        self.assertIs(T.add_intent_kinds(self.base, self.path, 0.0), self.base)
        self.assertIs(T.add_intent_kinds(self.base, None, 1.0), self.base)

    def test_weight_is_the_share_of_the_file_that_is_added(self):
        self.assertEqual(T.add_intent_kinds(self.base, self.path, 1.0), self.base + self.extra)
        half = T.add_intent_kinds(self.base, self.path, 0.5)
        self.assertEqual(len(half), 10 + 20)
        self.assertEqual(half, T.add_intent_kinds(self.base, self.path, 0.5))       # seeded
        self.assertEqual(len({r["user"] for r in half[10:]}), 20)
        more = T.add_intent_kinds(self.base, self.path, 2.25)
        self.assertEqual(len(more), 10 + 80 + 10)

    def test_evaluation_data_is_refused(self):
        held = self.root / "heldout"
        held.mkdir()
        for marker in ("EVAL_ONLY", ".EVAL_ONLY"):
            (held / marker).write_text("eval only\n")
            f = held / "intent_kinds_actor.jsonl"
            f.write_text(self.path.read_text())
            self.assertTrue(T.is_eval_only(f))
            with self.assertRaises(SystemExit):
                T.add_intent_kinds(self.base, f, 1.0)
            (held / marker).unlink()
        self.assertFalse(T.is_eval_only(self.path))
        marked = self.root / "train" / "marked.jsonl"
        marked.write_text(json.dumps({"user": "u", "EVAL_ONLY": True}) + "\n")
        with self.assertRaises(SystemExit):
            T.add_intent_kinds(self.base, marked, 1.0)


if __name__ == "__main__":
    unittest.main()
