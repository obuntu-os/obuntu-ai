#!/usr/bin/env python3
"""Keep benchmark / evaluation data out of training.

Rule: anything used to score a model (Obuntu grounding captures marked EVAL_ONLY, Gym held-out
tasks, OSWorld, ScreenSpot, SLURP/MASSIVE test splits, held-out sets of S1/S2) never goes into a
training mix.

    decontam.py filter --train mix.jsonl --eval DIR_OR_JSONL [--eval ...] --out clean.jsonl
    decontam.py check  --train mix.jsonl --eval DIR_OR_JSONL [--eval ...]      (exit 1 on overlap)

A training row is dropped when
  * its image (by content hash) appears in any eval set, or
  * its text (instruction / utterance / goal / prompt, normalised) appears in any eval set, or
  * its file lives under a directory containing an EVAL_ONLY marker.
Training builders call `guard_paths()` / `Decontaminator.keep()` directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Iterable

MARKER = "EVAL_ONLY"
TEXT_KEYS = ("instruction", "utterance", "text", "goal", "prompt", "query")


def is_eval_path(p: str | pathlib.Path) -> bool:
    p = pathlib.Path(p).resolve()
    for d in [p] + list(p.parents):
        if (d / MARKER).exists():
            return True
    return False


def guard_paths(paths: Iterable[str | pathlib.Path]) -> None:
    bad = [str(p) for p in paths if is_eval_path(p)]
    if bad:
        raise SystemExit(f"refusing to train on evaluation data (EVAL_ONLY): {', '.join(bad[:3])}")


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _texts(row: dict) -> list[str]:
    out = []
    for k in TEXT_KEYS:
        v = row.get(k)
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):                       # e.g. Gym goals: several phrasings
            out.extend(x for x in v if isinstance(x, str))
    for m in row.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
            out.append(m["content"])
    return [t for t in (norm_text(x) for x in out) if len(t) >= 8]


def _image_path(row: dict, base: pathlib.Path) -> pathlib.Path | None:
    img = row.get("image")
    if not isinstance(img, str):
        return None
    p = pathlib.Path(img)
    return p if p.is_absolute() else base / p


_hash_cache: dict[str, str] = {}


def file_hash(p: pathlib.Path) -> str | None:
    k = str(p)
    if k not in _hash_cache:
        try:
            _hash_cache[k] = hashlib.sha1(p.read_bytes()).hexdigest()
        except OSError:
            return None
    return _hash_cache[k]


def _rows(src: pathlib.Path) -> Iterable[tuple[dict, pathlib.Path]]:
    files = [src] if src.is_file() else sorted(src.rglob("*.jsonl"))
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line), f.parent
                    except ValueError:
                        continue


class Decontaminator:
    def __init__(self, eval_sources: Iterable[str | pathlib.Path]):
        self.images: set[str] = set()
        self.texts: set[str] = set()
        for s in eval_sources:
            for row, base in _rows(pathlib.Path(s)):
                self.texts.update(_texts(row))
                ip = _image_path(row, base)
                if ip is not None:
                    h = file_hash(ip)
                    if h:
                        self.images.add(h)

    def why_drop(self, row: dict, base: pathlib.Path) -> str | None:
        ip = _image_path(row, base)
        if ip is not None:
            if is_eval_path(ip):
                return "eval-dir"
            h = file_hash(ip)
            if h and h in self.images:
                return "image"
        if any(t in self.texts for t in _texts(row)):
            return "text"
        return None

    def keep(self, row: dict, base: pathlib.Path = pathlib.Path(".")) -> bool:
        return self.why_drop(row, base) is None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["filter", "check"])
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    train = pathlib.Path(a.train)
    if is_eval_path(train):
        print(f"{train} is marked EVAL_ONLY", file=sys.stderr)
        return 1
    d = Decontaminator(a.eval)
    kept, dropped = [], {}
    for row, base in _rows(train):
        why = d.why_drop(row, base)
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        else:
            kept.append(row)
    print(json.dumps({"kept": len(kept), "dropped": dropped,
                      "eval_images": len(d.images), "eval_texts": len(d.texts)}))
    if a.mode == "filter":
        if not a.out:
            ap.error("--out is required for filter")
        with open(a.out, "w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        return 0
    return 1 if dropped else 0


if __name__ == "__main__":
    sys.exit(main())
