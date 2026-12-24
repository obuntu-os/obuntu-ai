#!/usr/bin/env python3
"""Mix multiple GRPO JSONL datasets with controlled weights, deduplication, and strict decontamination.

    mix_rows.py --primary gnome_filtered.jsonl --secondary groundcua_filtered.jsonl \
        --secondary-frac 0.28 --eval-dir ~/obuntu-models/benchmarks --out train_mix.jsonl [--seed 7]

Ensures:
  * None of the inputs live under an EVAL_ONLY tree.
  * No row belongs to tools/datasets/held_out_apps.py.
  * No instruction matches any desktop evaluation benchmark (OSWorld-G, UI-Vision, ScreenSpot-Pro, ScreenSpot-v2,
    groundcua-dev).
  * Duplicate (image, normalized instruction) pairs are dropped.
  * Output rows are deterministically shuffled across sources, apps, and view scales.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "datasets"))
sys.path.insert(0, str(HERE.parents[1] / "datasets" / "gnome_vm"))
import build_rows as BR  # noqa: E402
from decontam import is_eval_path, norm_text  # noqa: E402


def load_clean(path: pathlib.Path, eval_texts: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if is_eval_path(path):
        raise SystemExit(f"Refusing to mix EVAL_ONLY file: {path}")
    kept: list[dict[str, Any]] = []
    dropped: collections.Counter[str] = collections.Counter()
    seen: set[tuple[str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if BR.held_out(str(r.get("app") or "")):
            dropped["held_out_app"] += 1
            continue
        nt = norm_text(str(r.get("instruction") or ""))
        if not nt or nt in eval_texts:
            dropped["eval_text"] += 1
            continue
        key = (str(r.get("image") or ""), nt)
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(r)
    return kept, dict(dropped)


def mix_lists(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
    secondary_frac: float,
    seed: int = 7,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    p = list(primary)
    s = list(secondary)
    rng.shuffle(p)
    rng.shuffle(s)
    if not s or secondary_frac <= 0.0:
        return p
    if not p:
        return s
    target_s = int(round(len(p) * secondary_frac / max(1e-6, 1.0 - secondary_frac)))
    chosen_s = s[: min(len(s), max(1, target_s))]
    mixed = p + chosen_s
    rng.shuffle(mixed)
    return mixed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primary", type=pathlib.Path, required=True)
    ap.add_argument("--secondary", type=pathlib.Path, default=None)
    ap.add_argument("--secondary-frac", type=float, default=0.28)
    ap.add_argument("--eval-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    _, eval_texts = BR.all_eval_refs(a.eval_dir)
    prim, drop_p = load_clean(a.primary, eval_texts)
    sec, drop_s = load_clean(a.secondary, eval_texts) if a.secondary else ([], {})
    mixed = mix_lists(prim, sec, a.secondary_frac, seed=a.seed)
    if not mixed:
        raise SystemExit("No rows left after mixing and decontamination")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8")
    summary = {
        "total": len(mixed),
        "primary_loaded": len(prim),
        "secondary_loaded": len(sec),
        "dropped_primary": drop_p,
        "dropped_secondary": drop_s,
        "crops": sum(r.get("view") is not None for r in mixed),
        "by_kind": dict(collections.Counter(str(r.get("kind") or "unknown") for r in mixed)),
        "by_app_top15": dict(collections.Counter(str(r.get("app") or "unknown") for r in mixed).most_common(15)),
    }
    a.out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
