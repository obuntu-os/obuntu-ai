#!/usr/bin/env python3
"""Evaluate the learned verifier against the rule verifier on the SAME rows of the held-out (EVAL_ONLY) Gym families.

    veval.py --labels ~/obuntu-models/verifier/labels-eval.jsonl --model ~/obuntu-models/verifier/verifier-v1.json --out report.json

Thresholds are the ones stored in the model (calibrated on out-of-fold train predictions); nothing here tunes on eval.
The "equal coverage" line picks the model threshold that answers `yes` as often as the rules do, only to compare precision.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer import verifier as V  # noqa: E402
from computer import verifier_model as M  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def ece(p, y, bins=10):
    e = 0.0
    for i in range(bins):
        m = (p >= i / bins) & (p < (i + 1) / bins + (1e-9 if i == bins - 1 else 0))
        if m.any():
            e += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return float(e)


def prec(pred, y):
    n = int(pred.sum())
    k = int((y[pred] == 1).sum())
    return {"answered_yes": n, "true_yes": k, "precision": round(k / n, 3) if n else None, "ci95": wilson(k, n),
            "recall": round(k / max(1, int((y == 1).sum())), 3)}


def masked(view):
    out = dict(view)
    out["elements"] = [e for e in view.get("elements", []) if not M._VOLATILE.match(str(e[1]))]
    return out


def rule_pred(head, r, mask=False):
    b, af = (masked(r["before"]), masked(r["after"])) if mask else (r["before"], r["after"])
    v = V.verdict(b, af, r["action"], r["ok"], r["goal"])
    if head == "goal_done":
        return "yes" if v["goal_done"] == "yes" and v["confidence"] >= 0.9 else "unknown"
    if v["confidence"] < V.MIN_CONFIDENCE:
        return "unknown"
    return "yes" if v["effect"] == "worked" else "no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels)]
    model = M.load(a.model)
    out = {}
    for head in ("goal_done", "step_worked"):
        rs = [r for r in rows if r["head"] == head]
        y = np.array([r["label"] for r in rs])
        kinds = np.array([r["kind"] for r in rs])
        t0 = time.perf_counter()
        lat = []
        p = []
        for r in rs:
            t = time.perf_counter()
            f = M.featurize(r["goal"], r["start"], r["before"], r["action"], r["after"], r["ok"])
            p.append(model.predict(head, f))
            lat.append((time.perf_counter() - t) * 1000)
        p = np.array(p)
        h = model.heads[head]
        rp = np.array([rule_pred(head, r) for r in rs])
        rm = np.array([rule_pred(head, r, True) for r in rs])
        yes_model = p >= h.threshold
        o = {"rows": len(rs), "positives": int(y.sum()), "families": len({r["family"] for r in rs}),
             "model_auc": auc(p, y), "model_acc_at_0.5": round(float(((p >= 0.5) == (y == 1)).mean()), 3), "model_ece": round(ece(p, y), 3),
             "model_threshold_yes": h.threshold, "model_at_threshold": prec(yes_model, y),
             "rules_yes": prec(rp == "yes", y), "rules_masked_yes": prec(rm == "yes", y), "rules_masked_no": {"answered_no": int((rm == "no").sum()), "false_no": int(((rm == "no") & (y == 1)).sum())},
             "rules_unsure_or_no": {"unknown": int((rp == "unknown").sum()), "no": int((rp == "no").sum())},
             "latency_ms_mean": round(float(np.mean(lat)), 3), "latency_ms_p99": round(float(np.percentile(lat, 99)), 3)}
        n_rule = int((rp == "yes").sum())
        if n_rule:
            thr = np.sort(p)[::-1][n_rule - 1]
            o["model_at_rule_coverage"] = {**prec(p >= thr, y), "threshold": round(float(thr), 3)}
        by = {}
        for k in sorted(set(kinds)):
            m = kinds == k
            by[k] = {"n": int(m.sum()), "model_says_yes": int(yes_model[m].sum()), "rules_say_yes": int((rp[m] == "yes").sum())}
        o["by_kind"] = by
        if head == "step_worked":      # the rule effect on the negatives it should catch
            o["rules_say_no_on_negatives"] = int(((rp == "no") & (y == 0)).sum())
            no = p <= h.threshold_no
            o["model_says_no"] = {"answered_no": int(no.sum()), "true_no": int((no & (y == 0)).sum()), "false_no": int((no & (y == 1)).sum()),
                                  "precision_no": round(float((y[no] == 0).mean()), 3) if no.any() else None, "threshold_no": h.threshold_no}
            o["model_no_by_kind"] = {k: int((no & (kinds == k)).sum()) for k in sorted(set(kinds))}
        # PR points
        o["precision_recall"] = {str(t): prec(p >= t, y) for t in (0.5, 0.7, 0.9, 0.95, 0.99)}
        out[head] = o
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.out:
        pathlib.Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
