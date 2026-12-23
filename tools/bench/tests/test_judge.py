#!/usr/bin/env python3
"""tools/bench/judge.py against a fake `claude` CLI. No network, no subscription use.

    python3 tools/bench/tests/test_judge.py
"""
from __future__ import annotations

import json
import pathlib
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import judge as J  # noqa: E402

FAKE = """#!/usr/bin/env python3
import json, os, pathlib, sys
log = pathlib.Path(os.environ["FAKE_LOG"])
calls = json.loads(log.read_text()) if log.is_file() else []
calls.append({"argv": sys.argv[1:], "cwd": os.getcwd(), "files": sorted(os.listdir("."))})
log.write_text(json.dumps(calls))
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "flaky" and len(calls) == 1:
    print(json.dumps({"is_error": True, "result": "overloaded"})); sys.exit(1)
if mode == "bad":
    print("not json"); sys.exit(1)
print(json.dumps({"is_error": False, "total_cost_usd": 0.07,
                  "structured_output": {"key_points": ["order placed"], "verdict": "failure", "reason": "not submitted"}}))
"""


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp())
        self.fake = self.d / "claude"
        self.fake.write_text(FAKE)
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        self.log = self.d / "calls.json"
        import os
        os.environ["FAKE_LOG"] = str(self.log)
        os.environ.pop("FAKE_MODE", None)
        self.shots = []
        for i in range(10):
            p = self.d / f"s{i}.png"
            p.write_bytes(b"png")
            self.shots.append(str(p))

    def calls(self):
        return json.loads(self.log.read_text())

    def test_verdict_and_isolation(self):
        r = J.judge({"id": "t1", "task": "Place the order", "actions": ["click Buy"], "screenshots": self.shots},
                    claude=str(self.fake), max_shots=3)
        self.assertEqual((r["verdict"], r["shots_used"], r["shots_total"], r["cost_usd"]), ("failure", 3, 10, 0.07))
        c = self.calls()[0]
        argv = c["argv"]
        self.assertEqual(argv[argv.index("--model") + 1], "claude-sonnet-5-6")
        self.assertEqual(argv[argv.index("--tools") + 1], "Read")
        self.assertNotIn("--bare", argv)
        self.assertIn("--json-schema", argv)
        self.assertEqual(c["files"], ["shot01.png", "shot02.png", "shot03.png"])   # last 3 copied into an empty folder
        self.assertNotEqual(pathlib.Path(c["cwd"]).resolve(), self.d.resolve())
        self.assertIn("3 of 10", argv[-1])
        self.assertIn("1. click Buy", argv[-1])

    def test_one_retry_then_ok(self):
        import os
        os.environ["FAKE_MODE"] = "flaky"
        r = J.judge({"task": "x", "screenshots": self.shots[:1]}, claude=str(self.fake))
        self.assertEqual((r["verdict"], r["attempts"]), ("failure", 2))

    def test_error_is_recorded_not_guessed(self):
        import os
        os.environ["FAKE_MODE"] = "bad"
        r = J.judge({"task": "x"}, claude=str(self.fake))
        self.assertIsNone(r["verdict"])
        self.assertIn("error", r)
        self.assertEqual(J.summary([r])["errors"], 1)

    def test_many_resumes(self):
        import os
        trajs = self.d / "t.jsonl"
        trajs.write_text("".join(json.dumps({"id": f"t{i}", "task": "x"}) + "\n" for i in range(3)))
        out = self.d / "v.jsonl"
        os.environ["OBUNTU_JUDGE_CLAUDE"] = str(self.fake)
        try:
            J.main(["many", str(trajs), "-o", str(out)])
            J.main(["many", str(trajs), "-o", str(out)])
        finally:
            os.environ.pop("OBUNTU_JUDGE_CLAUDE")
        self.assertEqual(len(self.calls()), 3)          # second pass judged nothing again
        self.assertEqual(len(out.read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=1)
