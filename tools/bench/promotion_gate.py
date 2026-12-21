#!/usr/bin/env python3
"""Promotion gate: replace a shipped model only if it is measurably better and nowhere measurably worse.

Rule ("improve without downgrading"):
  * on every TARGET suite the candidate must win with paired McNemar p < --alpha (default 0.05);
  * on every GUARD suite it must not lose significantly (p < --alpha with fewer wins than losses), and its
    accuracy may not drop by more than --max-drop points (default 1.0) even when that drop is not significant.
Anything else keeps the shipped model. Each suite is a pair of bench_industry-style `<suite>.json` files
with per-item "items" records (see compare_runs.py).

Usage:
  promotion_gate.py --target osworld-g BASE.json CAND.json [--target ...] [--guard ui-vision BASE.json CAND.json ...]
Exit status 0 = promote, 1 = keep the shipped model. Prints a JSON report.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare_runs import load_items, paired  # noqa: E402


def decide(targets: list[tuple[str, dict[str, Any]]], guards: list[tuple[str, dict[str, Any]]],
           alpha: float = 0.05, max_drop: float = 1.0) -> dict[str, Any]:
    reasons: list[str] = []
    for name, r in targets:
        if not (r["wins"] > r["losses"] and r["p_value"] < alpha):
            reasons.append(f"{name}: not a significant gain ({r['delta_pts']:+.2f} pts, "
                           f"{r['wins']}/{r['losses']}, p={r['p_value']:.3f})")
    for name, r in guards:
        if r["losses"] > r["wins"] and r["p_value"] < alpha:
            reasons.append(f"{name}: significant regression ({r['delta_pts']:+.2f} pts, p={r['p_value']:.3f})")
        elif r["delta_pts"] < -max_drop:
            reasons.append(f"{name}: dropped {r['delta_pts']:+.2f} pts (limit -{max_drop:g})")
    if not targets:
        reasons.append("no target suite given")
    return {"promote": not reasons, "reasons": reasons,
            "targets": {n: r for n, r in targets}, "guards": {n: r for n, r in guards}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", nargs=3, action="append", default=[], metavar=("NAME", "BASE", "CAND"))
    ap.add_argument("--guard", nargs=3, action="append", default=[], metavar=("NAME", "BASE", "CAND"))
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--max-drop", type=float, default=1.0, help="largest allowed accuracy drop on a guard suite (points)")
    a = ap.parse_args(argv)
    targets = [(n, paired(load_items(pathlib.Path(b)), load_items(pathlib.Path(c)))) for n, b, c in a.target]
    guards = [(n, paired(load_items(pathlib.Path(b)), load_items(pathlib.Path(c)))) for n, b, c in a.guard]
    rep = decide(targets, guards, a.alpha, a.max_drop)
    print(json.dumps(rep, indent=1))
    return 0 if rep["promote"] else 1


if __name__ == "__main__":
    sys.exit(main())
