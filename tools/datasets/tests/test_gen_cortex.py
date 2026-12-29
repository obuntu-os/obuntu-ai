#!/usr/bin/env python3
"""Unit tests for tools/datasets/gen_cortex.py."""
from __future__ import annotations

import ast
import json
import pathlib
import random
import re
import shlex
import subprocess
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
    def test_schema_categories_and_split_disjointness(self):
        train_rows, dev_rows, stats = gc.generate_dataset(n_train=400, n_dev=80, seed=7)
        self.assertGreater(len(train_rows), 300)
        self.assertGreater(len(dev_rows), 50)
        for cat in ("os_terminal", "office", "browser", "dev_creative", "recovery"):
            self.assertIn(cat, stats["by_category"])

        # Zero prompt leakage AND zero task-goal leakage between train and dev
        tr_prompts = {r["messages"][1]["content"] for r in train_rows}
        dv_prompts = {r["messages"][1]["content"] for r in dev_rows}
        self.assertEqual(len(tr_prompts & dv_prompts), 0)

        tr_goals = {gc._normalize_text(r["goal"]) for r in train_rows}
        dv_goals = {gc._normalize_text(r["goal"]) for r in dev_rows}
        self.assertEqual(len(tr_goals & dv_goals), 0)

        for row in train_rows + dev_rows:
            msgs = row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
            think, obj = _extract_think_and_json(msgs[2]["content"])
            self.assertGreater(len(think), 10)
            self.assertIn(obj["action"], gc.VALID_ACTIONS)
            self.assertTrue(isinstance(obj.get("say"), str) and obj["say"].strip())
            if obj["action"] == "run_in_terminal":
                cmd = obj.get("cmd") or ""
                self.assertTrue(cmd)
                self.assertIn("open_new", obj)
                if cmd.startswith("python3 -c "):
                    parts = shlex.split(cmd)
                    self.assertEqual(parts[:2], ["python3", "-c"])
                    ast.parse(parts[2])
            if obj["action"] == "sequence":
                self.assertIsInstance(obj.get("steps"), list)
                self.assertGreaterEqual(len(obj["steps"]), 2)
                self.assertLessEqual(len(obj["steps"]), 3)

    def test_generated_settings_commands_execute_cleanly(self):
        rng = random.Random(123)
        seen_json = False
        seen_vscode = False
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td)
            for _ in range(250):
                for row in gc._gen_os_terminal_episode(rng, "train"):
                    _, obj = _extract_think_and_json(row["messages"][2]["content"])
                    cmd = obj.get("cmd", "")
                    if "config.json" in cmd and not seen_json:
                        m = re.search(r"~/[^'\" ]+/config\.json", row["goal"])
                        self.assertIsNotNone(m)
                        rel = m.group(0)[2:]
                        cfg_p = home / rel
                        cfg_p.parent.mkdir(parents=True, exist_ok=True)
                        cfg_p.write_text('{"keep": 1}\n', encoding="utf-8")
                        res = subprocess.run(["bash", "-c", cmd], env={"HOME": str(home), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
                        self.assertEqual(res.returncode, 0, res.stderr)
                        updated = json.loads(cfg_p.read_text(encoding="utf-8"))
                        self.assertEqual(updated["keep"], 1)
                        self.assertGreaterEqual(len(updated), 2)
                        seen_json = True
                for row in gc._gen_dev_creative_episode(rng, "train"):
                    _, obj = _extract_think_and_json(row["messages"][2]["content"])
                    cmd = obj.get("cmd", "")
                    if "settings.json" in cmd and not seen_vscode:
                        res = subprocess.run(["bash", "-c", cmd], env={"HOME": str(home), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
                        self.assertEqual(res.returncode, 0, res.stderr)
                        settings_p = home / ".config/Code/User/settings.json"
                        self.assertTrue(settings_p.is_file())
                        data = json.loads(settings_p.read_text(encoding="utf-8"))
                        self.assertEqual(len(data), 1)
                        seen_vscode = True
                if seen_json and seen_vscode:
                    break
        self.assertTrue(seen_json)
        self.assertTrue(seen_vscode)

    def test_app_specific_shortcuts_and_form_priority(self):
        rng = random.Random(55)
        checked_shortcut = 0
        checked_form = 0
        for _ in range(300):
            for row in gc._gen_dev_creative_episode(rng, "train"):
                if "use the keyboard shortcut to" in row["goal"]:
                    _, obj = _extract_think_and_json(row["messages"][2]["content"])
                    checked_shortcut += 1
                    if "select all text and copy it" in row["goal"]:
                        self.assertEqual(obj["action"], "sequence")
                        self.assertEqual([s["keys"] for s in obj["steps"]], ["ctrl+a", "ctrl+c"])
                    if "VLC Media Player" in row["goal"] or "GIMP" in row["goal"]:
                        self.assertNotIn("browser tab", row["goal"])
                        self.assertNotIn("address bar", row["goal"])
            ep = gc._gen_browser_episode(rng, "train")
            if ep and "(priority " in ep[0]["goal"]:
                checked_form += 1
                self.assertEqual(len(ep), 2)
                self.assertIn("Priority", ep[0]["messages"][1]["content"])
                _, obj1 = _extract_think_and_json(ep[0]["messages"][2]["content"])
                _, obj2 = _extract_think_and_json(ep[1]["messages"][2]["content"])
                self.assertEqual(obj1["action"], "sequence")
                self.assertEqual([s["element_id"] for s in obj1["steps"]], ["e1", "e2", "e3"])
                self.assertEqual(obj2["action"], "click")
                self.assertEqual(obj2["element_id"], "e4")
        self.assertGreater(checked_shortcut, 10)
        self.assertGreater(checked_form, 10)

    def test_zero_pii_and_decontamination_formats(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            # Directory containing BOTH .json (with list-valued goal) and .jsonl
            (tdp / "gym_tasks.json").write_text(json.dumps({
                "goal": ["Create a gzipped tar archive of ~/Documents/atlas and save it to ~/Backups/atlas_backup.tar.gz."],
            }))
            (tdp / "more_eval.jsonl").write_text(
                json.dumps({"instruction": "Configure Ubuntu GNOME to enable dark mode."}) + "\n"
            )
            train_rows, dev_rows, stats = gc.generate_dataset(n_train=150, n_dev=30, seed=11, decontam_paths=[tdp])
            self.assertEqual(stats["eval_exact_loaded"], 2)
            for row in train_rows + dev_rows:
                blob = json.dumps(row).lower()
                self.assertIsNone(re.search(r"/home/(?!user\b)[a-z0-9_-]+", blob))
                self.assertNotIn("example.com", blob)
                self.assertNotIn("atlas_backup.tar.gz", row["goal"].lower())
                self.assertNotIn("enable dark mode", row["goal"].lower())

            # Empty directory must raise ValueError instead of silently disabling decontamination
            empty_dir = tdp / "empty_eval"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                gc.load_eval_instructions([empty_dir])

    def test_discovery_first_and_offline_episodes(self):
        rng = random.Random(99)
        seen = {"find": False, "dconf": False, "vlcrc": False, "fill_down": False}
        for _ in range(300):
            for row in gc._gen_os_terminal_episode(rng, "train"):
                _, obj = _extract_think_and_json(row["messages"][2]["content"])
                cmd = obj.get("cmd", "")
                if cmd.startswith("find ~ "):
                    seen["find"] = True
                if "dconf dump /org/gnome/terminal/" in cmd:
                    seen["dconf"] = True
                if "vlcrc" in cmd:
                    seen["vlcrc"] = True
                    parts = shlex.split(cmd)
                    ast.parse(parts[2])
            for row in gc._gen_office_episode(rng, "train"):
                _, obj = _extract_think_and_json(row["messages"][2]["content"])
                if obj["action"] == "sequence" and any(s.get("keys") == "ctrl+d" for s in obj.get("steps", [])):
                    seen["fill_down"] = True
        for k, v in seen.items():
            self.assertTrue(v, f"Missing expected discovery/offline episode: {k}")


if __name__ == "__main__":
    unittest.main()
