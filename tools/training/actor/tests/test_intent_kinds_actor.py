#!/usr/bin/env python3
"""The intent-kinds train split as actor rows (actor_data.py --intent-kinds). Offline, no GPU, no datasets."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import actor_data as AD  # noqa: E402  (puts tools/datasets on sys.path)
import gen_intent_kinds as IK  # noqa: E402
from decontam import Decontaminator  # noqa: E402


class IntentKindsActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ik = pathlib.Path(cls.tmp.name) / "ik"
        cls.data = IK.generate(seed=7, n_train=500, n_heldout=150)
        IK.write(cls.ik, cls.data, render=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rows_have_the_actor_training_format(self):
        rows = AD.intent_kinds_rows(self.ik, 200)
        self.assertEqual(rows, AD.intent_kinds_rows(self.ik, 200))
        self.assertGreaterEqual(len(rows), 200)                      # in-app requests add their second step
        actions = set()
        for r in rows:
            self.assertEqual(set(r) >= {"mode", "image", "system", "user", "answer", "src", "text"}, True)
            self.assertEqual((r["mode"], r["image"], r["system"]), ("elements", None, AD.ELEMENTS_SYSTEM))
            self.assertTrue(r["src"].startswith("intent_kinds/"))
            obj = json.loads(r["answer"])
            actions.add(obj["action"])
            self.assertTrue(obj["say"])
            if obj["action"] == "open_app":
                self.assertTrue(obj["target"])                       # never an open_app without a target
            if obj["action"] == "set":
                self.assertIn(obj["capability"], IK.L.CAPABILITIES)
                self.assertIsInstance(obj["value"], str)
            self.assertIn(f"GOAL: {r['text']}", r["user"])
        self.assertEqual(actions, {"set", "open_app", "focus_window", "key", "open_url"})
        self.assertEqual(len(AD.intent_kinds_rows(self.ik)), sum(1 + len(r["then"]) for r in self.data["train"]))

    def test_no_row_names_a_public_validation_app_or_a_heldout_request(self):
        rows = AD.intent_kinds_rows(self.ik)
        for r in rows:
            for app in AD.HELD_OUT_APPS:
                self.assertNotIn(app.lower(), r["text"].lower())
        dc = Decontaminator([self.ik / "heldout"])                   # what build() adds to its eval sources
        self.assertGreater(len(dc.texts), 100)
        self.assertTrue(all(dc.keep({"instruction": r["text"], "image": None}) for r in rows))
        self.assertFalse(dc.keep({"instruction": self.data["heldout"][0]["text"], "image": None}))
        with self.assertRaises(SystemExit):
            AD.intent_kinds_rows(self.ik / "heldout")


if __name__ == "__main__":
    unittest.main()
