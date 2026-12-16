#!/usr/bin/env python3
"""Tests for gen_plans (S2 planner training data). CPU only, a few seconds."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gen_plans as GP  # noqa: E402
from computer import planner as PL  # noqa: E402  (gen_plans puts the overlay on sys.path)


class GenPlansTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = pathlib.Path(cls.tmp.name)
        cls.stats = GP.generate(cls.out, seed=3, n=1500)
        cls.rows = [json.loads(line) for sp in ("train", "dev", "test")
                    for line in (cls.out / f"plans_{sp}.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def plans(self):
        for r in self.rows:
            yield r["goal"], json.loads(r["messages"][2]["content"])["steps"]

    def test_every_plan_is_accepted_unchanged_by_the_runtime(self):
        self.assertGreaterEqual(len(self.rows), 1400)
        for goal, steps in self.plans():
            self.assertEqual(PL._clean_steps({"steps": steps}), steps, goal)
            self.assertLessEqual(len(steps), PL.MAX_STEPS)

    def test_system_prompt_is_the_runtime_prompt(self):
        self.assertEqual(self.rows[0]["messages"][0]["content"], PL.SYSTEM_PROMPT)

    def test_placeholders_are_defined_before_use(self):
        for goal, steps in self.plans():
            defined: set[str] = set()
            for s in steps:
                for name in re.findall(r"\{\{(\w+)\}\}", s["instruction"]):
                    self.assertIn(name, defined, goal)
                if s["output"]:
                    self.assertNotIn(s["output"], defined, goal)
                    defined.add(s["output"])

    def test_buying_sending_and_posting_are_sensitive(self):
        for goal, steps in self.plans():
            for s in steps:
                if re.search(r"\b(checkout|send|publish)\b", s["instruction"], re.I) and s["kind"] == "gui":
                    self.assertTrue(s["sensitive"], (goal, s))

    def test_shopping_always_asks_before_buying(self):
        for goal, steps in self.plans():
            for i, s in enumerate(steps):
                if "checkout" in s["instruction"]:
                    self.assertTrue(any(p["kind"] == "ask" for p in steps[:i]), goal)

    def test_splits_do_not_share_families(self):
        fam = {sp: {json.loads(line)["family"] for line in (self.out / f"plans_{sp}.jsonl").read_text().splitlines()}
               for sp in ("train", "test")}
        self.assertFalse(fam["train"] & fam["test"])
        self.assertTrue(fam["test"])


if __name__ == "__main__":
    unittest.main()
