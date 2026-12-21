#!/usr/bin/env python3
"""The intent-kinds train split in the S2 mix: opt-in, planner-valid, and decontaminated against its held-out
split. CPU only, no model, no downloads (tiny generated inputs)."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
import warnings

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "datasets"))
import build_s2_mix as M  # noqa: E402
import gen_intent_kinds as IK  # noqa: E402
import gen_plans as GP  # noqa: E402


def rows_of(p: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


class IntentKindsMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", ResourceWarning)             # build_s2_mix reads files without closing them
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        cls.data = IK.generate(seed=7, n_train=600, n_heldout=200)
        cls.ik = cls.root / "ik"
        IK.write(cls.ik, cls.data, render=False)
        GP.generate(cls.root / "gen", seed=3, n=200)
        cls.evald = cls.root / "evalsets"
        cls.evald.mkdir()
        (cls.evald / "EVAL_ONLY").write_text("eval only\n")
        (cls.evald / "hand_goals.jsonl").write_text(json.dumps({"goal": "sort out dinner for tonight"}) + "\n")
        held = cls.data["heldout"]
        cls.leak_exact = held[0]["text"]
        long = next(r["text"] for r in held if len(IK.toks(r["text"])) >= 6)
        words = long.split()
        cls.leak_near = " ".join(words[1:] + words[:1])               # the same words, re-ordered
        old = [M.row("Open the spreadsheet and sum column B", [M.step("gui", "Open the spreadsheet and sum column B",
                                                                    app="LibreOffice Calc")], "agentnet", "x"),
               M.row(cls.leak_exact, [M.step("command", "do it")], "agentnet", "x"),
               M.row(cls.leak_near, [M.step("command", "do it")], "agentnet", "x")]
        cls.mix = cls.root / "old-mix.jsonl"
        cls.mix.write_text("".join(json.dumps(r) + "\n" for r in old))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reweight(self, name: str, *extra: str) -> tuple[list[dict], dict]:
        out = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            rc = M.main(["--raw", str(self.root), "--gen", str(self.root / "gen"), "--out", str(out), "--from-mix",
                         str(self.mix), "--eval-dir", str(self.evald), "--n-gen", "40", "--n-extra", "20", *extra])
        self.assertEqual(rc, 0)
        return rows_of(out / "train.jsonl"), json.loads((out / "stats.json").read_text())

    def test_off_by_default(self):
        train, stats = self.reweight("plain")
        self.assertNotIn("intent_kinds", stats["train"])
        self.assertFalse(any(r.get("source") == "intent_kinds" for r in train))
        # without the flag the held-out split is not a decontamination source: the planted copy stays
        self.assertIn(self.leak_exact, [r["goal"] for r in train])

    def test_opt_in_adds_planner_rows_and_decontaminates_against_the_heldout_split(self):
        train, stats = self.reweight("with-ik", "--intent-kinds", str(self.ik), "--n-intent-kinds", "150")
        ik = [r for r in train if r.get("source") == "intent_kinds"]
        self.assertEqual(len(ik), 150)
        self.assertEqual(stats["train"]["intent_kinds"], 150)
        self.assertEqual(stats["after_decontam"]["intent_kinds"], 150)
        kinds = set()
        for r in ik:
            self.assertEqual(r["messages"][0]["content"], M.PL.SYSTEM_PROMPT)
            steps = json.loads(r["messages"][2]["content"])["steps"]
            self.assertTrue(M.plan_ok(steps), r["goal"])
            kinds.add(steps[0]["kind"])
        self.assertEqual(kinds, {"command", "gui"})
        # the planted held-out goal and its re-ordered twin are gone; the unrelated row stays
        goals = [r["goal"] for r in train]
        self.assertNotIn(self.leak_exact, goals)
        self.assertNotIn(self.leak_near, goals)
        self.assertIn("Open the spreadsheet and sum column B", goals)
        self.assertGreaterEqual(stats["decontam_dropped"].get("exact", 0), 1)
        self.assertGreaterEqual(stats["decontam_dropped"].get("near", 0), 1)
        held = {IK.norm_text(r["text"]) for r in self.data["heldout"]}
        self.assertFalse(held & {IK.norm_text(g) for g in goals})

    def test_rows_come_from_the_train_split_only(self):
        rows = M.intent_kinds_rows(self.ik, 50, 13)
        self.assertEqual(len(rows), 50)
        self.assertEqual(rows, M.intent_kinds_rows(self.ik, 50, 13))
        train_goals = {r["text"] for r in self.data["train"]}
        self.assertTrue(all(r["goal"] in train_goals and r["source"] == "intent_kinds" for r in rows))
        with self.assertRaises(SystemExit):                           # the held-out folder cannot be mixed in
            M.intent_kinds_rows(self.ik / "heldout", 10, 13)

    def test_filter_only_uses_the_heldout_split_too(self):
        f = self.root / "filter.jsonl"
        f.write_text(self.mix.read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            M.main(["--raw", str(self.root), "--gen", str(self.root / "gen"), "--out", str(self.root / "x"),
                    "--eval-dir", str(self.evald), "--filter-only", str(f), "--intent-kinds", str(self.ik)])
        self.assertEqual([r["goal"] for r in rows_of(f)], ["Open the spreadsheet and sum column B"])


if __name__ == "__main__":
    unittest.main()
