#!/usr/bin/env python3
"""Paired comparison of two benchmark runs on the same items (bench_industry `<suite>.json` with "items").

At n=510 (OSWorld-G) an unpaired accuracy difference needs ~4 points to clear noise. A paired test only
looks at items where the two runs disagree, so it detects much smaller real changes, and says when an
apparent gain is noise.

Usage: compare_runs.py BASELINE.json CANDIDATE.json [--json]
Reports both accuracies, the candidate's wins/losses on disagreeing items, and the exact two-sided
McNemar (binomial sign-test) p-value.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any


def mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value: binomial(n=wins+losses, p=0.5) tail, doubled and capped at 1."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(base: list[dict[str, Any]], cand: list[dict[str, Any]]) -> dict[str, Any]:
    bmap = {(r["i"], r.get("key")): int(r["hit"]) for r in base}
    cmap = {(r["i"], r.get("key")): int(r["hit"]) for r in cand}
    keys = sorted(set(bmap) & set(cmap))
    if not keys:
        raise ValueError("no common items (different benchmark, or runs without per-item records)")
    wins = sum(1 for k in keys if cmap[k] and not bmap[k])
    losses = sum(1 for k in keys if bmap[k] and not cmap[k])
    n = len(keys)
    acc_b = sum(bmap[k] for k in keys) / n
    acc_c = sum(cmap[k] for k in keys) / n
    return {"n": n, "baseline_acc": round(acc_b, 4), "candidate_acc": round(acc_c, 4),
            "delta_pts": round(100 * (acc_c - acc_b), 2), "wins": wins, "losses": losses,
            "p_value": round(mcnemar_exact(wins, losses), 4),
            "unmatched": len(set(bmap) ^ set(cmap))}


def load_items(path: pathlib.Path) -> list[dict[str, Any]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "items" not in d:
        raise SystemExit(f"{path}: no per-item records (re-run with a bench_industry that writes 'items')")
    return d["items"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=pathlib.Path)
    ap.add_argument("candidate", type=pathlib.Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = paired(load_items(a.baseline), load_items(a.candidate))
    if a.json:
        print(json.dumps(r))
    else:
        verdict = "significant" if r["p_value"] < 0.05 else "not significant (noise at this n)"
        print(f"n={r['n']}  baseline {100 * r['baseline_acc']:.2f}%  candidate {100 * r['candidate_acc']:.2f}%  "
              f"delta {r['delta_pts']:+.2f} pts  wins {r['wins']} / losses {r['losses']}  "
              f"McNemar p={r['p_value']:.4f}  -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
