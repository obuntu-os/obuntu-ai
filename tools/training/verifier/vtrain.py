#!/usr/bin/env python3
"""Train the Obuntu verifier heads (goal_done, step_worked) on TRAIN labels only; export one JSON file.

    vtrain.py --labels ~/obuntu-models/verifier/labels-train.jsonl --out ~/obuntu-models/verifier/verifier-v2.json

Model: L2-regularised logistic regression on `verifier_model.featurize` features (exact convex L-BFGS solver),
with regularization strength and optional inverse-family-size weighting chosen per head by Leave-One-Family-Out
(LOFO) cross-validation with strictly fold-local feature standardisation (no mean/std leakage across folds).
Platt calibration and decision thresholds come solely from the out-of-fold predictions on train; no held-out
data is touched. Output uses schema `obuntu-verifier-model/1` (drop-in compatible with `verifier_model.py`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer import verifier_model as M  # noqa: E402

TARGET = {"goal_done": 0.99, "step_worked": 0.95}
MIN_SUPPORT = {"goal_done": 20, "step_worked": 20}
L2_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)


def feats_of(r):
    return M.featurize(r["goal"], r["start"], r["before"], r["action"], r["after"], r["ok"])


def names_for(head, all_names):
    """No action features: the labels' actions are Gym shell commands, Pilot's are clicks and typing, so the model reads the
    screen change against the goal only. result_ok is constant in these labels (failed steps are rules' job)."""
    base = [n for n in all_names if not n.startswith("act_") and n != "result_ok"]
    if head == "goal_done":
        return [n for n in base if not n.startswith("s_")]
    return base


def sample_weights(y: np.ndarray, fams: np.ndarray, family_balanced: bool) -> np.ndarray:
    pos_rate = max(1e-9, float(y.mean()))
    neg_rate = max(1e-9, float(1.0 - y.mean()))
    w = np.where(y > 0.5, 0.5 / pos_rate, 0.5 / neg_rate)
    if family_balanced:
        counts = Counter(fams)
        w = w * np.array([1.0 / counts[f] for f in fams], dtype=np.float64)
    return w


def fit_linear(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> tuple[np.ndarray, float]:
    """Exact convex L2-regularised weighted logistic regression solved in float64 with L-BFGS."""
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    wt = torch.tensor(w, dtype=torch.float64)
    wt = wt / wt.sum().clamp(min=1e-12)
    W = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ W + b, yt, reduction="none") * wt).sum()
        loss = loss + 0.5 * l2 * (W * W).sum()
        loss.backward()
        return loss

    opt.step(clo)
    return W.detach().numpy(), float(b.detach().item())


def platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200)
    zt = torch.tensor(z, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)

    def clo():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(a * zt + b, yt)
        l.backward()
        return l

    opt.step(clo)
    return float(a.detach().item()), float(b.detach().item())


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    e, n = 0.0, len(p)
    for i in range(bins):
        m = (p >= i / bins) & (p < (i + 1) / bins + (1e-9 if i == bins - 1 else 0))
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def auc(p: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def cv_splits(fams: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-One-Family-Out when <=30 families, else deterministic 5-fold grouped by family."""
    uniq = sorted(set(fams))
    if len(uniq) <= 30:
        return [(fams != u, fams == u) for u in uniq]
    folds = np.array([int(hashlib.sha1(("f" + str(f)).encode()).hexdigest(), 16) % 5 for f in fams])
    return [(folds != k, folds == k) for k in range(5)]


def train_head(rs: list[dict], all_names: list[str], head: str) -> tuple[dict, dict]:
    names = names_for(head, all_names)
    X = np.array([[feats_of(r).get(n, 0.0) for n in names] for r in rs], dtype=np.float64)
    y = np.array([r["label"] for r in rs], dtype=np.float64)
    fams = np.array([r["family"] for r in rs])
    splits = cv_splits(fams)

    best = None
    grid_report: dict[str, float] = {}
    for fb in (False, True):
        for l2 in L2_GRID:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, te in splits:
                if not te.any() or y[tr].min() == y[tr].max():
                    continue
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                w = sample_weights(y[tr], fams[tr], fb)
                W, b = fit_linear((X[tr] - mu) / sd, y[tr], w, l2)
                oof[te] = ((X[te] - mu) / sd) @ W + b
            pa, pb = platt(oof, y)
            ll = float(torch.nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(pa * oof + pb, dtype=torch.float64),
                torch.tensor(y, dtype=torch.float64),
            ))
            grid_report[f"lofo_cal_ll_fb{int(fb)}_l2_{l2}"] = round(ll, 4)
            if best is None or ll < best[0]:
                best = (ll, fb, l2, oof, pa, pb)

    cal_ll, fb, l2, oof, pa, pb = best
    p = 1.0 / (1.0 + np.exp(-np.clip(pa * oof + pb, -30.0, 30.0)))
    thr = None
    for t in np.arange(0.5, 1.0, 0.005):
        sel = p >= t
        if sel.sum() >= MIN_SUPPORT[head] and y[sel].mean() >= TARGET[head]:
            thr = float(round(t, 3))
            break
    if thr is None:
        thr = 0.99
    thr_no = None
    for t in np.arange(0.5, 0.0, -0.005):      # "no": largest p whose out-of-fold precision of "no" meets the target
        sel = p <= t
        if sel.sum() >= MIN_SUPPORT[head] and (1.0 - y[sel]).mean() >= TARGET[head]:
            thr_no = float(round(t, 3))
            break

    mean, std = X.mean(0), X.std(0) + 1e-6
    w_all = sample_weights(y, fams, fb)
    W, b = fit_linear((X - mean) / std, y, w_all, l2)
    layers = [{"w": [[round(float(v), 6)] for v in W], "b": [round(float(b), 6)]}]

    sel = p >= thr
    sel_no = (p <= thr_no) if thr_no is not None else np.zeros(len(y), dtype=bool)
    meta = {
        "model": "linear_lbfgs",
        "cv": f"lofo_{len(splits)}" if len(set(fams)) <= 30 else "group5",
        "family_balanced": fb,
        "l2": l2,
        "oof_cal_logloss": round(cal_ll, 4),
        "oof_auc": round(auc(oof, y), 4) if auc(oof, y) is not None else None,
        "rows": len(y),
        "positives": int(y.sum()),
        "families": len(set(fams)),
        "platt": [round(pa, 4), round(pb, 4)],
        "threshold": thr,
        "threshold_no": thr_no,
        "oof_ece": round(ece(p, y), 4),
        "oof_yes_at_threshold": int(sel.sum()),
        "oof_precision_yes": round(float(y[sel].mean()), 4) if sel.any() else None,
        "oof_recall_yes": round(float(sel[y > 0.5].mean()), 4),
        "oof_no_at_threshold": int(sel_no.sum()),
        "oof_precision_no": round(float((1.0 - y[sel_no]).mean()), 4) if sel_no.any() else None,
    }
    head_dict = {
        "features": names,
        "mean": mean.round(6).tolist(),
        "std": std.round(6).tolist(),
        "layers": layers,
        "platt": [round(pa, 6), round(pb, 6)],
        "threshold": thr,
        **({"threshold_no": thr_no} if thr_no is not None else {}),
        "meta": meta,
    }
    return head_dict, {**meta, "grid": grid_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels)]
    assert not any(r.get("EVAL_ONLY") for r in rows), "refusing to train on EVAL_ONLY rows"
    all_names = sorted(feats_of(rows[0]))
    out = {"schema": M.MODEL_SCHEMA, "version": "v2", "heads": {}}
    report = {}
    for head in ("goal_done", "step_worked"):
        rs = [r for r in rows if r["head"] == head]
        out["heads"][head], report[head] = train_head(rs, all_names, head)
    pathlib.Path(a.out).write_text(json.dumps(out))
    print(json.dumps({k: {mk: mv for mk, mv in v.items() if mk != "grid"} for k, v in report.items()}, indent=1))
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
