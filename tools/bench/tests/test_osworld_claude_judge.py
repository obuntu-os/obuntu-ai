#!/usr/bin/env python3
"""tools/bench/osworld/claude_judge.py against a fake `claude`. No network, no OSWorld checkout.

    python3 tools/bench/tests/test_osworld_claude_judge.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "osworld"))
import claude_judge as CJ  # noqa: E402

FAKE = """#!/usr/bin/env python3
import json, os, sys
json.dump({"argv": sys.argv[1:], "stdin": sys.stdin.read(), "files": sorted(os.listdir("."))}, open(os.environ["FAKE_LOG"], "w"))
if os.environ.get("FAKE_FAIL"):
    print(json.dumps({"is_error": True, "result": "overloaded"})); sys.exit(1)
print(json.dumps({"is_error": False, "result": " YES ", "total_cost_usd": 0.01, "num_turns": 2}))
"""


class ClaudeJudgeTests(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp())
        fake = self.d / "claude"
        fake.write_text(FAKE)
        fake.chmod(0o755)
        env = mock.patch.dict(os.environ, {"OBUNTU_JUDGE_CLAUDE": str(fake), "FAKE_LOG": str(self.d / "call.json"),
                                           "OBUNTU_JUDGE_LOG": str(self.d / "judge.jsonl")})
        env.start()
        self.addCleanup(env.stop)

    def call(self):
        return json.loads((self.d / "call.json").read_text())

    def test_text_only_keeps_the_prompt_and_has_no_tools(self):
        big = "Q" * 300_000   # longer than one argv entry may be
        self.assertEqual(CJ.ask(big, [], "Be strict."), "YES")
        c = self.call()
        self.assertEqual(c["stdin"], big)
        self.assertEqual(c["argv"][c["argv"].index("--system-prompt") + 1], "Be strict.")
        self.assertEqual(c["argv"][c["argv"].index("--tools") + 1], "")
        self.assertEqual(c["argv"][c["argv"].index("--model") + 1], "claude-sonnet-5-6")

    def test_images_keep_their_order(self):
        for n in ("b.png", "a.jpg"):
            (self.d / n).write_bytes(b"x")
        CJ.ask("same?", [str(self.d / "b.png"), str(self.d / "a.jpg")])
        c = self.call()
        self.assertEqual(c["files"], ["image01.png", "image02.jpg"])
        self.assertLess(c["stdin"].index("image01.png"), c["stdin"].index("image02.jpg"))
        self.assertTrue(c["stdin"].endswith("same?"))

    def test_failure_raises_and_is_logged(self):
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "1"}), self.assertRaisesRegex(CJ.JudgeError, "temporarily"):
            CJ.ask("x", [])
        self.assertFalse(json.loads((self.d / "judge.jsonl").read_text())["ok"])

    def test_install_catches_every_provider(self):
        backends, mc = types.ModuleType("backends"), types.ModuleType("model_client")
        backends.ModelBackend = type("ModelBackend", (), {"__init__": lambda s, c: setattr(s, "config", c)})
        ev = types.ModuleType("desktop_env.evaluators")
        ev.backends, ev.model_client = backends, mc
        with mock.patch.dict(sys.modules, {"desktop_env": types.ModuleType("desktop_env"), "desktop_env.evaluators": ev}):
            CJ.install()
        b = mc.create_backend(types.SimpleNamespace(provider="openai", model="gpt-4o"))
        self.assertEqual((b.config.provider, b.config.model), ("claude-subscription", "claude-sonnet-5-6"))
        self.assertEqual(b._generate_once("q", []), "YES")


if __name__ == "__main__":
    unittest.main(verbosity=1)
