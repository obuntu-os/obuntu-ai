#!/usr/bin/env python3
"""tools/bench/s2_gguf_gates.py helpers. No server, no model.

    python3 tools/bench/tests/test_s2_gguf_gates.py
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import s2_gguf_gates as G  # noqa: E402


class GatesTests(unittest.TestCase):
    def test_request_with_and_without_system(self) -> None:
        um = lambda g: f"Goal: {g}"  # noqa: E731
        with_sys = G.request("lock", "SYS", um)
        self.assertEqual([m["role"] for m in with_sys["messages"]], ["system", "user"])
        no_sys = G.request("lock", None, um)
        self.assertEqual(no_sys["messages"], [{"role": "user", "content": "Goal: lock"}])
        self.assertEqual(no_sys["temperature"], 0)
        self.assertEqual(no_sys["max_tokens"], 640)

    def test_gate_items_pair_by_index_and_goal(self) -> None:
        rows = [{"goal": "a"}, {"goal": "b"}]
        scored = [{"ask_ok": True, "valid": True}, {"ask_ok": False, "valid": True}]
        self.assertEqual(G.gate_items(rows, scored, "ask_ok"),
                         [{"i": 0, "key": "a", "hit": True}, {"i": 1, "key": "b", "hit": False}])
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from compare_runs import paired
        base = G.gate_items(rows, scored, "ask_ok")
        cand = G.gate_items(rows, [{"ask_ok": True}, {"ask_ok": True}], "ask_ok")
        r = paired(base, cand)
        self.assertEqual((r["n"], r["wins"], r["losses"]), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
