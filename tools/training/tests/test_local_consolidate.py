"""Unit tests for tools/training/local_consolidate.py (Experiment 6 privacy & CLS replay)."""
from __future__ import annotations

import json
import os
import pathlib
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import local_consolidate as LC  # noqa: E402


class LocalConsolidatePrivacyTests(unittest.TestCase):
    def test_blocks_microsoft_teams_and_chat_and_email_and_auth(self) -> None:
        blocked_cases = [
            {"goal": "Reply to Alex in Microsoft Teams", "status": "done", "steps": []},
            {"goal": "Click send", "window_class": "teams-for-linux", "status": "done", "steps": []},
            {"goal": "Open standup", "url": "https://teams.microsoft.com/l/chat/123", "status": "done", "steps": []},
            {"goal": "Check messages", "window_class": "Slack", "status": "done", "steps": []},
            {"goal": "Send email", "window_class": "org.mozilla.Thunderbird", "status": "done", "steps": []},
            {"goal": "Unlock vault", "window_class": "Bitwarden", "status": "done", "steps": []},
            {"goal": "Transfer money", "url": "https://online.barclays.co.uk/", "status": "done", "steps": []},
            {"goal": "Login", "steps": [{"action": "type_secret", "target": "Password"}]},
        ]
        for ep in blocked_cases:
            ok, reason = LC.inspect_episode_privacy(ep)
            self.assertFalse(ok, f"Expected blocked for {ep}")
            self.assertIsNotNone(reason)

    def test_blocks_pii_and_secrets_in_any_field(self) -> None:
        pii_cases = [
            {"goal": "Send file to alice.smith@example.com", "status": "done"},
            {"goal": "Call 07700 900123", "status": "done"},
            {"goal": "Enter postcode SW1A 1AA", "status": "done"},
            {"goal": "Use token ghp_1234567890abcdef1234567890abcdef", "status": "done"},
            {"goal": "Type password=supersecret", "status": "done"},
            {"goal": "Open /home/alice/.ssh/id_ed25519", "status": "done"},
        ]
        for ep in pii_cases:
            ok, reason = LC.inspect_episode_privacy(ep)
            self.assertFalse(ok, f"Expected PII rejection for {ep}")
            self.assertIsNotNone(reason)

    def test_accepts_safe_desktop_episode_and_scrubs_home_path(self) -> None:
        ep = {
            "goal": "Switch theme to dark mode and open /home/alice/projects/demo",
            "window_class": "org.gnome.Nautilus",
            "status": "done",
            "steps": [
                {"action": "set", "capability": "theme.mode", "value": "dark", "ok": True},
                {"action": "click", "target": "Wrong button", "ok": False},
                {"action": "open_app", "target": "files", "ok": True},
            ],
        }
        ok, reason = LC.inspect_episode_privacy(ep)
        self.assertTrue(ok, f"Unexpected reject: {reason}")
        cleaned = LC.scrub_episode(ep)
        assert cleaned is not None
        self.assertNotIn("/home/alice", cleaned["goal"])
        self.assertIn("~/projects/demo", cleaned["goal"])
        self.assertTrue(cleaned["local_only"])
        self.assertTrue(cleaned["never_publish"])

        # Failed retry is kept in history context, never emitted as an imitated target
        sft = LC.episode_to_sft_rows(cleaned)
        self.assertEqual(len(sft), 2)
        self.assertIn("failed:", sft[1]["user"])

    def test_refuses_git_repo_and_tmp_output_dirs(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[3]
        with self.assertRaises(SystemExit):
            LC.assert_safe_local_output_dir(repo_root / "should-not-write")
        with self.assertRaises(SystemExit):
            LC.assert_safe_local_output_dir(pathlib.Path("/tmp/personal-adapter"))

    def test_build_mix_and_private_permissions(self) -> None:
        episodes = [
            {"goal": "Reply in Teams", "status": "done", "steps": [{"action": "click", "target": "Send"}]},
            {"goal": "Turn on night light", "status": "done", "steps": [{"action": "set", "capability": "display.nightlight", "value": True}]},
        ]
        replay = [
            {"system": "s", "user": f"old prompt {i}", "answer": '{"action":"open_app","target":"files"}'}
            for i in range(10)
        ]
        mix, stats = LC.build_consolidation_mix(episodes, replay, replay_ratio=3.0, seed=1)
        self.assertEqual(stats["episodes_accepted"], 1)
        self.assertEqual(stats["episodes_rejected"], 1)
        self.assertEqual(stats["local_sft_rows"], 1)
        self.assertEqual(stats["replay_rows"], 3)
        self.assertEqual(len(mix), 4)

        cache_root = pathlib.Path.home() / ".cache"
        cache_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(cache_root)) as d:
            out_dir = pathlib.Path(d) / "priv"
            p = out_dir / "mix.jsonl"
            LC.write_private_jsonl(p, mix)
            self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
            self.assertEqual(LC.verify_private_output_dir(out_dir), [])


if __name__ == "__main__":
    unittest.main()
