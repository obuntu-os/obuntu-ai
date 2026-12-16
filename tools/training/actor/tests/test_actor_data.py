#!/usr/bin/env python3
"""Offline unit tests for tools/training/actor/actor_data.py (no GPU, no large datasets)."""
from __future__ import annotations

import json
import pathlib
import random
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import actor_data as AD  # noqa: E402


class ActorDataTests(unittest.TestCase):
    def test_say_produces_clean_json_safe_text(self):
        s = AD._say("Clicking", "Keyboard Layout (UK AltGr-safe)")
        self.assertNotIn("(", s)
        self.assertNotIn(")", s)
        self.assertNotIn("{", s)
        self.assertNotIn("}", s)
        raw = AD.j(action="click", x=434, y=241, say=s)
        parsed = json.loads(raw)
        self.assertEqual(parsed["say"], s)

    def test_map_cmd_handles_focuswindow_quotes_and_regex(self):
        self.assertEqual(
            AD.map_cmd("hyprctl dispatch focuswindow 'class:^(thunar)$'"),
            {"action": "focus_window", "target": "thunar"},
        )
        self.assertEqual(
            AD.map_cmd("hyprctl dispatch focuswindow class:(?i)^foot$"),
            {"action": "focus_window", "target": "foot"},
        )
        self.assertEqual(
            AD.map_cmd("$GYMCTL open-url 'https://docs.python.org/3/'"),
            {"action": "open_url", "text": "https://docs.python.org/3/"},
        )

    def test_synth_linux_steps_valid_json_and_no_heldout_apps(self):
        rows = AD.synth_linux_steps(random.Random(7), 70)
        self.assertEqual(len(rows), 70)
        actions = set()
        for r in rows:
            parsed = json.loads(r["answer"])
            actions.add(parsed["action"])
            self.assertIn("say", parsed)
            for app in AD.HELD_OUT_APPS:
                self.assertNotIn(app.lower(), r["text"].lower())
        self.assertTrue({"open_app", "focus_window", "open_url", "key", "scroll", "done"} <= actions)
        self.assertTrue(any(json.loads(r["answer"])["action"] == "ask_user" for r in rows))


if __name__ == "__main__":
    unittest.main()
