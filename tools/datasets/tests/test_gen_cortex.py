#!/usr/bin/env python3
"""Unit tests for tools/datasets/gen_cortex.py."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "datasets"))
import gen_cortex as gc  # noqa: E402


def _extract_think_and_json(assistant_text: str) -> tuple[str, dict]:
    m = re.match(r"^<think>\n(.*?)\n</think>\n(\{.*\})$", assistant_text, flags=re.S)
    assert m is not None, f"Bad assistant format: {assistant_text[:120]!r}"
    return m.group(1), json.loads(m.group(2))


class GenCortexTests(unittest.TestCase):
    def test_schema_and_all_categories(self):
        train_rows, dev_rows, stats = gc.generate_dataset(n_train=300, n_dev=60, seed=7)
        self.assertGreater(len(train_rows), 200)
        self.assertGreater(len(dev_rows), 40)
        for cat in ("os_terminal", "office", "browser", "dev_creative", "recovery"):
            self.assertIn(cat, stats["by_category"])

        # Zero prompt leakage between train and dev
        tr_prompts = {r["messages"][1]["content"] for r in train_rows}
        dv_prompts = {r["messages"][1]["content"] for r in dev_rows}
        self.assertEqual(len(tr_prompts & dv_prompts), 0)

        for row in train_rows + dev_rows:
            msgs = row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
            think, obj = _extract_think_and_json(msgs[2]["content"])
            self.assertGreater(len(think), 10)
            self.assertIn(obj["action"], gc.VALID_ACTIONS)
            self.assertTrue(isinstance(obj.get("say"), str) and obj["say"].strip())
            if obj["action"] == "run_in_terminal":
                self.assertTrue(obj.get("cmd"))
                self.assertIn("open_new", obj)
            if obj["action"] == "sequence":
                self.assertIsInstance(obj.get("steps"), list)
                self.assertGreaterEqual(len(obj["steps"]), 2)
                self.assertLessEqual(len(obj["steps"]), 3)

    def test_zero_pii_and_decontamination(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "eval_task.json"
            p.write_text(json.dumps({"instruction": "Create a gzipped tar archive of ~/Documents/atlas and save it to ~/Backups/atlas_backup.tar.gz."}))
            train_rows, dev_rows, stats = gc.generate_dataset(n_train=150, n_dev=30, seed=11, decontam_paths=[p])
            self.assertEqual(stats["eval_exact_loaded"], 1)
            for row in train_rows + dev_rows:
                blob = json.dumps(row).lower()
                self.assertIsNone(re.search(r"/home/(?!user\b)[a-z0-9_-]+", blob))
                self.assertNotIn("example.com", blob)
                self.assertNotIn("atlas_backup.tar.gz", row["goal"].lower())


if __name__ == "__main__":
    unittest.main()
