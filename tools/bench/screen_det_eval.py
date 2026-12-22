#!/usr/bin/env python3
"""Score screen detector ONNX files on the held-out screens through the OS's own code, and compare them pairwise.

    screen_det_eval.py --os-dir OBUNTU --data val.jsonl --model old=a.onnx --model new=b.onnx --out DIR [--workers 4]

Uses computer/screen_det.py from the OS checkout (same resize, padding, decode and NMS as the desktop), so the number is
what users get. An element is found when a box overlaps it at IoU >= 0.5 (one box each, class ignored); class accuracy
is over the found ones. DIR/<name>.jsonl keeps the counts per screen and is reused when the model and its .json card are unchanged.
The comparison resamples screens (paired bootstrap) and prints the 95% interval of the F1 difference.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import sys
from typing import Any

import numpy as np

_det: Any = None
_sd: Any = None


def match(boxes: np.ndarray, cls: np.ndarray, gt: np.ndarray, gt_cls: np.ndarray) -> tuple[int, int, int, int]:
    """(true positives, false positives, missed, right class); same rule as detect.py's evaluate()."""
    if len(boxes) == 0:
        return 0, 0, len(gt), 0
    lt, rb = np.maximum(boxes[:, None, :2], gt[None, :, :2]), np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    iou = inter / ((boxes[:, 2:] - boxes[:, :2]).prod(-1)[:, None] + (gt[:, 2:] - gt[:, :2]).prod(-1)[None] - inter + 1e-6)
    best, j = iou.max(1), iou.argmax(1)
    used: set[int] = set()
    ok = 0
    for i in np.argsort(-best, kind="stable"):
        if best[i] >= 0.5 and int(j[i]) not in used:
            used.add(int(j[i]))
            ok += int(cls[i] == gt_cls[j[i]])
    return len(used), len(boxes) - len(used), len(gt) - len(used), ok


def f1(c: np.ndarray) -> Any:
    """F1 from (..., [tp, fp, fn, ...]) sums."""
    return 2 * c[..., 0] / np.maximum(1, 2 * c[..., 0] + c[..., 1] + c[..., 2])


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """F1(b) - F1(a) with its 95% interval, resampling screens and keeping each screen's pair together."""
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, len(a), len(a))
        d[i] = f1(b[ix].sum(0)) - f1(a[ix].sum(0))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(f1(b.sum(0)) - f1(a.sum(0))), float(lo), float(hi)


def _start(os_dir: str, model: str) -> None:
    global _det, _sd
    import os
    os.environ["OBUNTU_SCREEN_DET_THREADS"] = "1"
    sys.path.insert(0, os_dir + "/overlay/usr/local/lib/obuntu")
    from computer import screen_det
    _sd, _det = screen_det, screen_det.Detector(pathlib.Path(model))


def _score(r: dict[str, Any]) -> list[int]:
    dets, scale, _w = _det.detect(r["image"])
    d = np.array([x[:4] for x in dets], np.float64).reshape(-1, 4)
    g = np.array([b[:4] for b in r["boxes"]], np.float64).reshape(-1, 4) * scale
    return list(match(d, np.array([x[4] for x in dets]), g, np.array([b[4] for b in r["boxes"]])))


def summary(c: np.ndarray) -> dict[str, Any]:
    tp, fp, fn, ok = (int(x) for x in c.sum(0))
    return {"screens": len(c), "f1": round(float(f1(c.sum(0))), 4), "recall": round(tp / max(1, tp + fn), 4),
            "precision": round(tp / max(1, tp + fp), 4), "class_acc": round(ok / max(1, tp), 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--os-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path.onnx; the first is the reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rows = [json.loads(x) for x in open(a.data)][:a.limit or None]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, np.ndarray] = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        card = pathlib.Path(path).with_suffix(".json")          # holds the threshold, so it is part of the model
        key = hashlib.sha256(pathlib.Path(path).read_bytes() + (card.read_bytes() if card.exists() else b"")).hexdigest()
        f = out / f"{name}.jsonl"
        old = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        if len(old) == len(rows) and all(o["model"] == key and o["image"] == r["image"] for o, r in zip(old, rows)):
            c = [o["counts"] for o in old]
        else:
            with cf.ProcessPoolExecutor(a.workers, initializer=_start, initargs=(a.os_dir, path)) as ex:
                c = list(ex.map(_score, rows, chunksize=8))
            f.write_text("".join(json.dumps({"image": r["image"], "model": key, "counts": x}) + "\n" for r, x in zip(rows, c)))
        res[name] = np.array(c)
        print(name, json.dumps(summary(res[name])), flush=True)
    ref = next(iter(res))
    for name in list(res)[1:]:
        d, lo, hi = bootstrap(res[ref], res[name])
        print(f"{name} - {ref}: F1 {d:+.4f} (95% {lo:+.4f} to {hi:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
