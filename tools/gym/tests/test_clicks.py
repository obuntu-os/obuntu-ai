#!/usr/bin/env python3
"""Unit tests for tools/gym/clicks.py (per-click Gym numbers and paired A/B). No VM.

    python3 tools/gym/tests/test_clicks.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import pathlib  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import clicks as C  # noqa: E402


def click(n, app="toolkit", how="raw", hit=True, nearest_px=0.0, ok=True):
    return {"n": n, "how": how, "app": app, "ok": ok, "model": [1, 2], "click": [1, 2], "ms": 12.0,
            "hit": {"id": "b1"} if hit else None, "to": None, "nearest_px": nearest_px}


def check(n, effect, cause="", **kw):
    return {"n": n, "check": effect, "cause": cause, **kw}


def write_run(root: pathlib.Path, tasks: dict[str, tuple[bool, list[dict]]], tags: dict[str, list] | None = None,
              agent: dict[str, dict] | None = None) -> pathlib.Path:
    root.mkdir(parents=True)
    with (root / "results.jsonl").open("w") as f:
        for tid, (ok, lines) in tasks.items():
            traj = root / "trajectories" / tid / "0"
            (traj / "pilot").mkdir(parents=True)
            (traj / "pilot" / "clicks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            f.write(json.dumps({"task": tid, "attempt": 0, "status": "success" if ok else "fail", "success": ok,
                                "reward": 1.0 if ok else 0.0, "steps": 3, "agent": {"seconds": 30.0, **(agent or {}).get(tid, {})},
                                "trajectory": str(traj), "tags": (tags or {}).get(tid, [])}) + "\n")
        f.write(json.dumps({"task": "skipped", "attempt": 0, "status": "skipped_requires"}) + "\n")
    return root


class ClicksTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="gym-clicks-"))

    def test_merge_and_causes(self):
        cs = C.merge_clicks([click(1), check(1, "worked"), click(2, hit=False, nearest_px=12), check(2, "no_effect"),
                             click(3, hit=False, nearest_px=80), check(3, "no_effect"), click(4), check(4, "worked", "wrong_effect"),
                             click(5, ok=False)])
        self.assertEqual([C.failure_cause(c) for c in cs],
                         ["", "no_change_off_element_<=30px", "no_change_off_element_>30px", "wrong_effect", "actuator_error"])

    def test_report_by_app_type(self):
        run = write_run(self.tmp / "a", {
            "t1": (True, [click(1), check(1, "worked")]),
            "t2": (False, [click(1, app="pixel", hit=False, nearest_px=-1), check(1, "no_effect")]),
            "t3": (True, []),
        }, tags={"t2": ["web", "pixel"], "t3": ["settings"]})
        s = C.summarize(C.load_run(run))
        self.assertEqual(s["tasks"], {"n": 3, "k": 2, "pct": 66.7})
        self.assertEqual(s["clicks"]["n"], 2)
        self.assertEqual(s["by_app"]["pixel"]["tasks"]["k"], 0)
        self.assertEqual(s["by_app"]["toolkit"]["tasks"]["n"], 2)   # t3 by its tags, t1 (no tags) by its clicks
        self.assertEqual(s["failure_causes"], {"no_change_nothing_near": 1})

    def test_compare_is_paired(self):
        base = write_run(self.tmp / "b", {f"t{i}": (i < 2, [click(1), check(1, "worked")]) for i in range(10)})
        cand = write_run(self.tmp / "c", {f"t{i}": (i < 9, [click(1), check(1, "worked")]) for i in range(10)})
        r = C.compare(C.load_run(base), C.load_run(cand))
        self.assertEqual((r["n"], r["wins"], r["losses"]), (10, 7, 0))
        self.assertLess(r["p_value"], 0.05)
        self.assertTrue(r["no_significant_regression"])
        r2 = C.compare(C.load_run(cand), C.load_run(base))
        self.assertFalse(r2["no_significant_regression"])

    def test_speed(self):
        run = write_run(self.tmp / "s", {"t1": (True, []), "t2": (False, [])})
        (run / "trajectories" / "t1" / "0" / "pilot" / "timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [
            {"n": 1, "observe_ms": 200, "think_ms": 1600, "act_ms": 200, "image": True, "tok_out": 40},
            {"n": 2, "observe_ms": 400, "think_ms": 2400, "act_ms": 200, "image": False, "tok_out": 60}]))
        sp = C.summarize(C.load_run(run))["speed"]
        self.assertEqual(sp["turns"], 2)
        self.assertEqual(sp["think_ms_median"], 2000.0)
        self.assertEqual(sp["think_share"], 0.8)
        self.assertEqual(sp["out_tok_per_s"], 25.0)
        self.assertEqual(sp["seconds_per_solved_task"], 60.0)   # 2 x 30 s for 1 solved
        self.assertEqual(sp["image_turn_share"], 0.5)

    def test_false_done(self):
        base = write_run(self.tmp / "fb", {"t1": (False, []), "t2": (False, []), "t3": (True, [])},
                         agent={"t1": {"handed_off": True}, "t2": {"claimed_ok": True}, "t3": {"claimed_ok": True}})
        cand = write_run(self.tmp / "fc", {"t1": (False, []), "t2": (False, []), "t3": (False, [])},
                         agent={"t1": {"claimed_ok": True}, "t2": {"claimed_ok": True}, "t3": {"claimed_ok": True}})
        s = C.summarize(C.load_run(base))
        self.assertEqual(s["endings"], {"handed_off": 1, "false_done": 1, "passed": 1})
        r = C.compare(C.load_run(base), C.load_run(cand))
        self.assertEqual(r["false_done"], {"base": 1, "cand": 3, "new": 2, "gone": 0, "p_value": 0.5})


if __name__ == "__main__":
    unittest.main(verbosity=1)
