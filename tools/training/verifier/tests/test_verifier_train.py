"""Unit tests for Obuntu verifier training (`tools/training/verifier/vtrain.py`)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

VER_DIR = pathlib.Path(__file__).resolve().parents[1]
ROOT = VER_DIR.parents[2]
sys.path.insert(0, str(VER_DIR))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer import verifier_model as M  # noqa: E402
import vtrain  # noqa: E402


def _view(cls="", title="", els=()):
    return {"class": cls, "title": title, "address": "", "url": "",
            "windows": [(cls, title)] if cls else [], "elements": list(els)}


def _synth_rows():
    rows = []
    fams = ["fam-a", "fam-b", "fam-c", "fam-d", "fam-e"]
    for i, fam in enumerate(fams):
        s = _view()
        good = _view("brave", f"Open page {fam}", [("button", f"Open {fam}", "")])
        other = _view("foot", "Terminal", [("textbox", "bash", "")])
        goal = f"open {fam} page in browser"
        for rep in range(3):
            rows.append({"head": "goal_done", "kind": "final", "label": 1, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": s, "after": good, "action": {}, "ok": True})
            rows.append({"head": "goal_done", "kind": "precheck", "label": 0, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": s, "after": s, "action": {}, "ok": True})
            rows.append({"head": "goal_done", "kind": "mismatch", "label": 0, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": s, "after": other, "action": {}, "ok": True})
            rows.append({"head": "step_worked", "kind": "progress", "label": 1, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": s, "after": good, "action": {}, "ok": True})
            rows.append({"head": "step_worked", "kind": "noop", "label": 0, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": s, "after": s, "action": {}, "ok": True})
            rows.append({"head": "step_worked", "kind": "undo", "label": 0, "family": fam, "task": f"{fam}-{rep}",
                         "goal": goal, "start": s, "before": good, "after": s, "action": {}, "ok": True})
    return rows


class VerifierTrainTests(unittest.TestCase):
    def test_cv_splits_lofo_and_group5(self):
        small = np.array(["a", "a", "b", "c"])
        sp = vtrain.cv_splits(small)
        self.assertEqual(len(sp), 3)
        for tr, te in sp:
            self.assertFalse((tr & te).any())
            self.assertTrue((tr | te).all())
        big = np.array([f"f{i}" for i in range(40)])
        self.assertEqual(len(vtrain.cv_splits(big)), 5)

    def test_train_head_exports_valid_schema(self):
        rows = _synth_rows()
        all_names = sorted(vtrain.feats_of(rows[0]))
        out = {"schema": M.MODEL_SCHEMA, "version": "v2", "heads": {}}
        for head in ("goal_done", "step_worked"):
            rs = [r for r in rows if r["head"] == head]
            hd, rep = vtrain.train_head(rs, all_names, head)
            out["heads"][head] = hd
            self.assertEqual(rep["model"], "linear_lbfgs")
            self.assertIn(rep["l2"], vtrain.L2_GRID)
            self.assertGreater(rep["oof_auc"], 0.8)
        m = M.VerifierModel(out)
        r_pos = next(r for r in rows if r["head"] == "step_worked" and r["label"] == 1)
        r_neg = next(r for r in rows if r["head"] == "step_worked" and r["label"] == 0)
        self.assertGreater(m.predict("step_worked", vtrain.feats_of(r_pos)),
                           m.predict("step_worked", vtrain.feats_of(r_neg)))

    def test_refuses_eval_only(self):
        rows = _synth_rows()[:2]
        rows[0]["EVAL_ONLY"] = True
        with tempfile.TemporaryDirectory() as d:
            lp = pathlib.Path(d) / "bad.jsonl"
            op = pathlib.Path(d) / "out.json"
            lp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            res = subprocess.run([sys.executable, str(VER_DIR / "vtrain.py"), "--labels", str(lp), "--out", str(op)],
                                 capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse(op.exists())


if __name__ == "__main__":
    unittest.main()
