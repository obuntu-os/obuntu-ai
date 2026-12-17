#!/usr/bin/env python3
"""Offline unit tests for tools/gym/selfplay.py (no VM, no GPU, no llama-server)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

GYM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYM))
import selfplay as SP  # noqa: E402


class SelfplayTests(unittest.TestCase):
    def test_server_argv_is_loopback_only_and_sets_mmproj(self):
        argv = SP.server_argv(
            pathlib.Path("/opt/llama-server"),
            pathlib.Path("/models/obuntu-actor-Q8_0.gguf"),
            pathlib.Path("/models/obuntu-actor-mmproj-f16.gguf"),
            18080,
            gpu=True,
            threads=4,
        )
        self.assertIn("127.0.0.1", argv)
        self.assertIn("--mmproj", argv)
        self.assertIn("--flash-attn", argv)
        self.assertIn("obuntu-actor", argv)

    def test_gym_argv_forces_train_split_and_shots(self):
        argv = SP.gym_argv(
            tasks="/tmp/tasks/*.json",
            out=pathlib.Path("/tmp/out"),
            record=pathlib.Path("/tmp/rec"),
            port=18080,
            attempts=2,
            cpus=4,
            mem=8192,
            max_tasks=10,
            per_family=2,
            agent=SP.DEFAULT_AGENT,
        )
        i = argv.index("--split")
        self.assertEqual(argv[i + 1], "train")
        self.assertIn("--record-shots", argv)
        self.assertIn("--host-model-port", argv)

    def test_refuses_eval_only_or_heldout_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            (p / "EVAL_ONLY").write_text("eval only\n")
            with self.assertRaises(SystemExit):
                SP.main([
                    "--model", str(p / "m.gguf"),
                    "--tasks", str(p / "*.json"),
                    "--out", str(p / "out"),
                    "--dry-run",
                ])
        with self.assertRaises(SystemExit):
            SP.main([
                "--model", "/tmp/m.gguf",
                "--tasks", "/tmp/heldout/*.json",
                "--out", "/tmp/out",
                "--dry-run",
            ])


if __name__ == "__main__":
    unittest.main()
