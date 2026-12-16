#!/usr/bin/env python3
"""Keep only crops whose label really is the visible text (GroundCUA labels are often an icon's description,
e.g. 'horizontal scroll bar' or 'close'): a permissively-licensed teacher recogniser (PP-OCRv5, Apache-2.0) must read it
within --cer (case-insensitive). Writes IN-shard -> OUT-shard (same tuples, only the kept ones).

    filter_crops.py --in train-raw --out train-clean --model en_rec.onnx --dict en_dict.txt [--cer 0.25]
"""
from __future__ import annotations

import argparse
import glob
import os
import pathlib
import pickle
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from evalrec import PPOcr, edit  # noqa: E402

_T = None


def _init(model, dic):
    global _T
    _T = PPOcr(model, dic)


def _keep(item, cer=0.25):
    a, ref, _ = item
    p = _T(a).strip().lower()
    r = ref.lower()
    return edit(p, r) / max(1, len(r)) <= cer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tot = kept = 0
    with Pool(a.procs, initializer=_init, initargs=(a.model, a.dict)) as pool:
        for f in sorted(glob.glob(a.inp + "/*.pkl")):
            dst = out / pathlib.Path(f).name
            if dst.exists():
                continue
            rows = pickle.load(open(f, "rb"))
            keep = pool.map(_keep, rows, chunksize=200)
            good = [r for r, k in zip(rows, keep) if k]
            pickle.dump(good, open(dst, "wb"))
            tot += len(rows)
            kept += len(good)
            print(f, len(rows), len(good), flush=True)
    print({"total": tot, "kept": kept})
    return 0


if __name__ == "__main__":
    sys.exit(main())
