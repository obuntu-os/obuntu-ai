"""Distillation mix for Actor Lite: train rows only, local teachers, talk rows included."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import distill_to_lite as D  # noqa: E402


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class DistillToLiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.actor = self.root / "actor.jsonl"
        self.s2 = self.root / "s2.jsonl"
        self.evald = self.root / "heldout"
        self.evald.mkdir()
        (self.evald / "EVAL_ONLY").write_text("eval only\n")
        write_jsonl(self.actor, [{
            "system": "pilot",
            "user": "GOAL: turn the volume down",
            "answer": "{\"action\":\"set\",\"capability\":\"audio.volume\",\"value\":\"-10\"}",
            "gold": {"action": "set"},
            "text": "turn the volume down",
            "src": "intent_kinds/set",
        }])
        write_jsonl(self.s2, [{
            "goal": "turn the volume down",
            "source": "intent_kinds",
            "messages": [
                {"role": "user", "content": "Goal: turn the volume down"},
                {"role": "assistant", "content": "{\"steps\":[{\"kind\":\"command\",\"instruction\":\"turn the volume down\"}]}"},
            ],
        }, {
            "goal": "held out goal that must not leak",
            "source": "intent_kinds",
            "messages": [
                {"role": "user", "content": "Goal: held out goal that must not leak"},
                {"role": "assistant", "content": "{\"steps\":[{\"kind\":\"ask\",\"instruction\":\"which one\"}]}"},
            ],
        }])
        write_jsonl(self.evald / "heldout.jsonl", [{"goal": "held out goal that must not leak"}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_mix_keeps_train_rows_and_drops_heldout_goals(self):
        mix = D.build_mix(self.actor, self.s2, [self.evald])
        texts = {r["text"] for r in mix}
        self.assertIn("turn the volume down", texts)
        self.assertNotIn("held out goal that must not leak", texts)
        self.assertTrue(any(r["src"] == "distill/talk" for r in mix))
        self.assertTrue(any(str(r["src"]).startswith("distill/s2") for r in mix))

    def test_refuses_eval_only_train_file(self):
        bad = self.evald / "actor.jsonl"
        write_jsonl(bad, [{"system": "x", "user": "y", "answer": "{}", "text": "zzzzzzzz"}])
        with self.assertRaises(SystemExit):
            D.build_mix(bad, self.s2, [self.evald])

    def test_base_mix_retained_and_decontaminated(self):
        base = self.root / "base.jsonl"
        write_jsonl(base, [
            {"system": "pilot", "user": "click e1", "answer": "{\"action\":\"click\",\"element_id\":\"e1\"}", "text": "click ok", "src": "base/click"},
            {"system": "pilot", "user": "held out goal that must not leak", "answer": "{}", "text": "held out goal that must not leak", "src": "base/leak"},
        ])
        mix = D.build_mix(self.actor, self.s2, [self.evald], base_mix_path=base)
        texts = {r["text"] for r in mix}
        self.assertIn("click ok", texts)
        self.assertNotIn("held out goal that must not leak", texts)


if __name__ == "__main__":
    unittest.main()
