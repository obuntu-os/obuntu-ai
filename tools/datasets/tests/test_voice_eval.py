#!/usr/bin/env python3
"""Offline tests for tools/datasets/gen_voice_eval.py (own voice eval sets): fixtures only, no model, no network."""
from __future__ import annotations

import json
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/datasets"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
import gen_voice_eval as G  # noqa: E402
try:
    from ai import cascade  # noqa: E402
except ImportError:
    cascade = None

SRC = [{"text": t, "route": "act", "intent": i} for t, i in [
    ("would you turn the volume up please", "os.volume_step"), ("obuntu close firefox", "os.close_app"),
    ("make it brighter", "os.brightness"), ("lock the screen", "menu.system.sys_lock"), ("press super k", "bind.x")]]


class VoiceEvalTests(unittest.TestCase):
    def test_dev_and_test_wordings_are_disjoint(self):
        for a, b in [(G.NEG_DEV, G.NEG_TEST), (G.MENTION_DEV, G.MENTION_TEST), (G.PAST_DEV, G.PAST_TEST), (G.HYPO_DEV, G.HYPO_TEST),
                     (G.CHAT_FRAMES_DEV, G.CHAT_FRAMES_TEST), (G.CHAT_NOUNS_DEV, G.CHAT_NOUNS_TEST), (G.CHAT_PLAIN_DEV, G.CHAT_PLAIN_TEST),
                     (G.FU_REPEAT_DEV, G.FU_REPEAT_TEST), (G.FU_REVERSE_DEV, G.FU_REVERSE_TEST), (G.FU_NOT_DEV, G.FU_NOT_TEST)]:
            self.assertFalse(set(a) & set(b))

    def test_base_phrase_strips_politeness(self):
        self.assertEqual(G.base_phrase("Would you turn the volume up please"), "turn the volume up")

    def test_traps_carry_the_command_but_are_not_commands(self):
        rows = G.build_split("dev", SRC, random.Random(1), n_per_wrap=3)
        traps = [r for r in rows if r["kind"] == "trap"]
        self.assertTrue(traps)
        self.assertTrue(all(r["route"] == "none" for r in traps))
        self.assertFalse(any("press super" in r["text"] for r in traps))      # key-binding rows are not commands S1 can run
        self.assertTrue(any("turn the volume up" in r["text"] for r in traps))
        self.assertTrue({"negation", "mention", "past", "hypothetical"} <= {r["sub"] for r in traps})

    def test_multiturn_gold_matches_the_resolver_rules(self):
        rows = G.build_multiturn("test")
        subs = {r["sub"] for r in rows}
        self.assertTrue({"repeat", "reverse", "not-a-followup", "stale", "no-history", "risky-previous"} <= subs)
        risky = [r for r in rows if r["sub"] == "risky-previous"]
        self.assertTrue(all(r["expect"] is None for r in risky))
        if cascade is not None:
            for aid, _ in G.NEVER_PREV[:1]:
                self.assertNotEqual(cascade.risk_tier({"id": aid, "argv": ["hyprctl", "dispatch", "closewindow"]}), "reversible")

    def test_cli_writes_dev_and_test_files(self):
        with tempfile.TemporaryDirectory() as d:
            held = pathlib.Path(d) / "held"
            held.mkdir()
            for s in ("dev", "test"):
                (held / f"s1_{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in SRC))
            out = pathlib.Path(d) / "out"
            subprocess.run([sys.executable, "-I", str(ROOT / "tools/datasets/gen_voice_eval.py"), "--heldout", str(held), "--out", str(out)],
                           check=True, capture_output=True)
            for s in ("dev", "test"):
                rows = [json.loads(x) for x in (out / f"voice_{s}.jsonl").read_text().splitlines()]
                self.assertEqual({r["split"] for r in rows}, {s})
                self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertTrue((out / "EVAL_ONLY").exists())


if __name__ == "__main__":
    unittest.main()
