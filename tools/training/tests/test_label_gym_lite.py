"""Gym train labels for Lite: oracle OS actions and successful Pilot steps only."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import label_gym_lite as L  # noqa: E402


class LabelGymLiteTests(unittest.TestCase):
    def test_oracle_mkdir_and_settings_become_os_actions(self):
        self.assertEqual(L.map_oracle_cmd("mkdir -p /tmp/Work")["op"], "mkdir")
        self.assertEqual(L.map_oracle_cmd("obuntu-do audio.volume 40")["action"], "set")
        self.assertIsNone(L.map_oracle_cmd("python3 -c 'print(1)'"))

    def test_heldout_and_failed_runs_are_skipped(self):
        tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(tmp.name)
        run = root / "train-ok"
        traj = run / "trajectories" / "t1" / "0" / "pilot"
        traj.mkdir(parents=True)
        (traj / "steps.jsonl").write_text(json.dumps({"kind": "set", "target": "audio.volume"}) + "\n")
        (run / "results.jsonl").write_text(
            json.dumps({"task": "t1", "family": "settings", "split": "train", "success": True,
                        "goal": "volume 40", "trajectory": str(traj.parent)}) + "\n" +
            json.dumps({"task": "t2", "family": "settings", "split": "heldout", "success": True,
                        "goal": "held out", "trajectory": str(traj.parent)}) + "\n" +
            json.dumps({"task": "t3", "family": "settings", "split": "train", "success": False,
                        "goal": "failed", "trajectory": str(traj.parent)}) + "\n"
        )
        rows = L.success_rows([run])
        texts = {r["text"] for r in rows}
        self.assertIn("volume 40", texts)
        self.assertNotIn("held out", texts)
        self.assertNotIn("failed", texts)
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
