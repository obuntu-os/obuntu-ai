#!/usr/bin/env python3
"""Train the Obuntu verifier heads (goal_done, step_worked) on TRAIN labels only; export one JSON file.

    vtrain.py --labels ~/obuntu-models/verifier/labels-train.jsonl --out ~/obuntu-models/verifier/verifier-v1.json

Model: logistic regression or a one-hidden-layer MLP (16 units) on `verifier_model.featurize` features, picked per head
by family-grouped 5-fold cross-validation on train. Calibration (Platt) and the decision threshold come from the
out-of-fold predictions (every row scored by a model that never saw its family), so no held-out data is touched.
Threshold = smallest p whose out-of-fold precision for "yes" meets the head's target (goal_done 0.99, step_worked 0.95).
"""
from __future__ import annotations

import argparse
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


def feats_of(r):
    return M.featurize(r["goal"], r["start"], r["before"], r["action"], r["after"], r["ok"])


def names_for(head, all_names):
    """No action features: the labels' actions are Gym shell commands, Pilot's are clicks and typing, so the model reads the
    screen change against the goal only. result_ok is constant in these labels (failed steps are rules' job)."""
    base = [n for n in all_names if not n.startswith("act_") and n != "result_ok"]
    if head == "goal_done":
        return [n for n in base if not n.startswith("s_")]
    return base


def fit(X, y, hidden, seed, epochs=300, wd=1e-2):
    torch.manual_seed(seed)
    d = X.shape[1]
    net = torch.nn.Linear(d, 1) if not hidden else torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=wd)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    w = torch.where(yt > 0.5, 0.5 / max(1e-9, float(yt.mean())), 0.5 / max(1e-9, 1 - float(yt.mean())))
    for _ in range(epochs):
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(1), yt, reduction="none") * w).mean()
        loss.backward()
        opt.step()
    return net


def logits(net, X):
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32)).squeeze(1).numpy()


def platt(z, y):
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200)
    zt, yt = torch.tensor(z, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def clo():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(a * zt + b, yt)
        l.backward()
        return l
    opt.step(clo)
    return float(a.detach()), float(b.detach())


def ece(p, y, bins=10):
    e, n = 0.0, len(p)
    for i in range(bins):
        m = (p >= i / bins) & (p < (i + 1) / bins + (1e-9 if i == bins - 1 else 0))
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def fold_of(fam):
    return int(hashlib.sha1(("f" + fam).encode()).hexdigest(), 16) % 5


def export_net(net):
    layers = [m for m in net.modules() if isinstance(m, torch.nn.Linear)] if not isinstance(net, torch.nn.Linear) else [net]
    return [{"w": l.weight.detach().numpy().T.round(6).tolist(), "b": l.bias.detach().numpy().round(6).tolist()} for l in layers]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels)]
    assert not any(r.get("EVAL_ONLY") for r in rows)
    all_names = sorted(feats_of(rows[0]))
    out = {"schema": M.MODEL_SCHEMA, "version": "v1", "heads": {}}
    report = {}
    for head in ("goal_done", "step_worked"):
        rs = [r for r in rows if r["head"] == head]
        names = names_for(head, all_names)
        X = np.array([[feats_of(r).get(n, 0.0) for n in names] for r in rs], dtype=np.float64)
        y = np.array([r["label"] for r in rs], dtype=np.float64)
        fam = [r["family"] for r in rs]
        folds = np.array([fold_of(f) for f in fam])
        mean, std = X.mean(0), X.std(0) + 1e-6
        Xn = (X - mean) / std
        best = None
        for hidden in (0, 16):
            oof = np.zeros(len(y))
            for k in range(5):
                tr, te = folds != k, folds == k
                if not te.any() or y[tr].min() == y[tr].max():
                    continue
                zs = [logits(fit(Xn[tr], y[tr], hidden, s), Xn[te]) for s in range(3)]
                oof[te] = np.mean(zs, 0)
            ll = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(oof), torch.tensor(y)))
            report.setdefault(head, {})[f"oof_logloss_{'mlp16' if hidden else 'linear'}"] = round(ll, 4)
            if best is None or ll < best[0]:
                best = (ll, hidden, oof)
        _, hidden, oof = best
        pa, pb = platt(oof, y)
        p = 1 / (1 + np.exp(-(pa * oof + pb)))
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
            if sel.sum() >= MIN_SUPPORT[head] and (1 - y[sel]).mean() >= TARGET[head]:
                thr_no = float(round(t, 3))
                break
        sel = p >= thr
        report[head].update({"model": "mlp16" if hidden else "linear", "rows": len(y), "positives": int(y.sum()), "families": len(set(fam)),
                             "platt": [round(pa, 4), round(pb, 4)], "threshold": thr, "threshold_no": thr_no,
                             "oof_ece": round(ece(p, y), 4), "oof_yes_at_threshold": int(sel.sum()),
                             "oof_precision_yes": round(float(y[sel].mean()), 4) if sel.any() else None,
                             "oof_recall_yes": round(float(sel[y > 0.5].mean()), 4)})
        nets = [fit(Xn, y, hidden, s) for s in range(3)]    # final model on all train rows; 3 seeds averaged into one net
        if hidden:
            net = torch.nn.Sequential(torch.nn.Linear(Xn.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
            with torch.no_grad():
                for i in (0, 2):
                    net[i].weight.copy_(torch.stack([n[i].weight for n in nets]).mean(0))
                    net[i].bias.copy_(torch.stack([n[i].bias for n in nets]).mean(0))
        else:
            net = torch.nn.Linear(Xn.shape[1], 1)
            with torch.no_grad():
                net.weight.copy_(torch.stack([n.weight for n in nets]).mean(0))
                net.bias.copy_(torch.stack([n.bias for n in nets]).mean(0))
        out["heads"][head] = {"features": names, "mean": mean.round(6).tolist(), "std": std.round(6).tolist(), "layers": export_net(net),
                              "platt": [pa, pb], "threshold": thr, **({"threshold_no": thr_no} if thr_no is not None else {}),
                              "meta": report[head]}
    pathlib.Path(a.out).write_text(json.dumps(out))
    print(json.dumps(report, indent=1))
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
