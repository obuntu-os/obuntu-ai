#!/usr/bin/env python3
"""Unit tests for tools/training/actor/distill_actor.py."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import distill_actor as DA  # noqa: E402


class _FakeTokenizer:
    def __init__(self) -> None:
        chars = list("0123456789(), ")
        self.tok2id = {c: i for i, c in enumerate(chars)}
        self.tok2id[", "] = len(chars)

    def __len__(self) -> int:
        return len(self.tok2id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.tok2id:
            return [self.tok2id[text]]
        out: list[int] = []
        i = 0
        while i < len(text):
            if text[i : i + 2] == ", ":
                out.append(self.tok2id[", "])
                i += 2
            elif text[i] in self.tok2id:
                out.append(self.tok2id[text[i]])
                i += 1
            else:
                return []
        return out


class DistillActorTests(unittest.TestCase):
    def test_is_held_out_app_catches_all_six_and_variants(self) -> None:
        for app in ("Anki", "Blender", "GIMP", "Geany", "Signal", "VLC Media Player", "vlc", "gimp-2.10"):
            self.assertTrue(DA.is_held_out_app(app), app)
        for app in ("VS Code", "LibreOffice Calc", "Chrome", "Firefox", "Settings", "Files"):
            self.assertFalse(DA.is_held_out_app(app), app)

    def test_map_logprobs_to_student_ids_aligns_and_rejects_mismatch(self) -> None:
        tok = _FakeTokenizer()
        reply = "(51, 88)"
        lp_content = [
            {"token": "(", "logprob": -0.01, "top_logprobs": [{"token": "(", "logprob": -0.01}]},
            {"token": "5", "logprob": -0.2, "top_logprobs": [{"token": "5", "logprob": -0.2}, {"token": "4", "logprob": -1.7}]},
            {"token": "1", "logprob": -0.3, "top_logprobs": [{"token": "1", "logprob": -0.3}, {"token": "2", "logprob": -1.4}]},
            {"token": ", ", "logprob": -0.01, "top_logprobs": [{"token": ", ", "logprob": -0.01}]},
            {"token": "8", "logprob": -0.1, "top_logprobs": [{"token": "8", "logprob": -0.1}, {"token": "9", "logprob": -2.3}]},
            {"token": "8", "logprob": -0.4, "top_logprobs": [{"token": "8", "logprob": -0.4}, {"token": "7", "logprob": -1.2}]},
            {"token": ")", "logprob": -0.01, "top_logprobs": [{"token": ")", "logprob": -0.01}]},
        ]
        kd = DA.map_logprobs_to_student_ids(reply, lp_content, tok, max_k=8)
        self.assertIsNotNone(kd)
        assert kd is not None
        self.assertEqual(len(kd), len(tok.encode(reply)))
        # Digit '5' should have two mapped entries (id for '5' and id for '4')
        self.assertEqual(kd[1][0][0], tok.tok2id["5"])
        self.assertEqual(kd[1][1][0], tok.tok2id["4"])

        # Mismatched reply must return None instead of misaligned IDs
        self.assertIsNone(DA.map_logprobs_to_student_ids("(99, 88)", lp_content, tok))

    def test_cascade_agreement_ok(self) -> None:
        ok, pt = DA.cascade_agreement_ok((500.0, 300.0), (510.0, 305.0), None, 1920, 1080, agree_thresh=0.025)
        self.assertTrue(ok)
        self.assertEqual(pt, (510.0, 305.0))

        # Large Stage 1/2 disagreement without Stage 3 -> rejected
        ok2, _ = DA.cascade_agreement_ok((100.0, 100.0), (500.0, 500.0), None, 1920, 1080, agree_thresh=0.025)
        self.assertFalse(ok2)

        # Stage 2 & Stage 3 agree tightly -> accepted with Stage 3 point
        ok3, pt3 = DA.cascade_agreement_ok((100.0, 100.0), (500.0, 500.0), (505.0, 502.0), 1920, 1080, agree_thresh=0.025)
        self.assertTrue(ok3)
        self.assertEqual(pt3, (505.0, 502.0))

    def test_mix_builds_train_grpo_and_calib_and_blocks_held_out(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            img = root / "ok.png"
            img.write_bytes(b"fake")
            labeled = root / "labeled.jsonl"
            kd_file = root / "kd.jsonl"
            pseudo = root / "pseudo.jsonl"
            pilot = root / "pilot.jsonl"

            labeled.write_text(
                json.dumps({"id": "r1", "image": str(img), "view": None, "instruction": "Click Save",
                            "bbox": [0.4, 0.4, 0.5, 0.5], "kind": "functional", "app": "VS Code",
                            "src": "groundcua-it/functional"}) + "\n"
                + json.dumps({"id": "r2", "image": str(img), "view": [0, 0, 512, 332], "instruction": "Click Run",
                              "bbox": [0.2, 0.2, 0.3, 0.3], "kind": "atspi-button", "app": "vscode",
                              "src": "gnome-vm/vscode"}) + "\n"
            )
            kd_file.write_text(
                json.dumps({"id": "r1", "teacher_hit": True, "teacher_reply": "(450, 450)",
                            "student_hit": False, "kd_topk": [[[1, -0.1]]]}) + "\n"
            )
            pseudo.write_text(
                json.dumps({"id": "p1", "image": str(img), "instruction": "Click Zoom", "app": "Files",
                            "kind": "unlabeled-icon", "accepted": True, "full_reply": "(300, 300)",
                            "crop_view": [100, 100, 612, 432], "crop_reply": "(500, 500)",
                            "kd_full": [[[1, -0.2]]], "kd_crop": [[[2, -0.1]]]}) + "\n"
            )
            pilot.write_text(
                json.dumps({"mode": "elements", "image": None, "system": "SYS", "user": "Click e1",
                            "answer": "{\"action\":\"click\",\"element_id\":\"e1\"}", "src": "gym/files",
                            "text": "Click e1"}) + "\n"
            )
            out = root / "mixed"
            rc = DA.main(["mix", "--labeled", str(labeled), "--teacher-kd", str(kd_file),
                          "--teacher-pseudo", str(pseudo), "--pilot-clean", str(pilot),
                          "--out", str(out), "--golden-repeat", "2"])
            self.assertEqual(rc, 0)
            card = json.loads((out / "mix-card.json").read_text())
            # r1 (x2 golden repeat) + r2 (gt) + p1 full + p1 crop + 1 pilot = 6 rows
            self.assertEqual(card["train_rows"], 6)
            self.assertEqual(card["kd_rows"], 4)
            self.assertEqual(card["grpo_pool_rows"], 2)
            self.assertTrue((out / "calib.txt").is_file())

            # Adding a held-out app must fail hard
            labeled.write_text(
                json.dumps({"id": "bad", "image": str(img), "view": None, "instruction": "Click Layer",
                            "bbox": [0.1, 0.1, 0.2, 0.2], "kind": "icon", "app": "GIMP",
                            "src": "groundcua-it/icon"}) + "\n"
            )
            with self.assertRaises(SystemExit):
                DA.main(["mix", "--labeled", str(labeled), "--out", str(root / "bad_out")])


if __name__ == "__main__":
    unittest.main()
