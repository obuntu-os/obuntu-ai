#!/usr/bin/env python3
"""Pack the screen detector's training set for a Kaggle run: shrunk screens + box rows, no held-out screens.

    pack_screen_dataset.py --data boxes-groundcua.jsonl --data boxes-osatlas.jsonl --held-out val.jsonl --out DIR

A training row is dropped when its image is a held-out image, falls in detect.py's hash split, or is a near-duplicate
of a held-out screen (256-bit difference hash within --max-hamming bits). A further ~1.2% (--dev) go to dev.jsonl:
training runs pick their checkpoint on those, so the held-out screens are only ever used for the final score.

Pictures are shrunk to 1178 px on the long edge (detect.py's largest training scale, 1024 x 1.15; never enlarged) and
saved as 4:4:4 JPEG. DIR gets train.jsonl, dev.jsonl, stats.json and imgs.tar (uncompressed; Kaggle unpacks it).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
from groundcua_it import dhash, min_hamming  # noqa: E402

LONG_EDGE = 1178


def bucket(image: str) -> float:
    """detect.py's split value: held out below 0.04."""
    return int(hashlib.sha1(image.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def scale_row(r: dict[str, Any], name: str, w: int, h: int, nw: int, nh: int) -> dict[str, Any]:
    sx, sy = nw / w, nh / h
    return {"image": name, "width": nw, "height": nh, "source": r.get("source"), "license": r.get("license"),
            "boxes": [[round(b[0] * sx, 2), round(b[1] * sy, 2), round(b[2] * sx, 2), round(b[3] * sy, 2), b[4], ""] for b in r["boxes"]]}


def _hash(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return dhash(im.convert("RGB"))


def _pack(job: tuple[int, dict[str, Any], int]) -> tuple[int, np.ndarray | None, bytes, dict[str, Any] | None]:
    from PIL import Image
    i, r, q = job
    try:
        with Image.open(r["image"]) as im:
            im = im.convert("RGB")
    except OSError:
        return i, None, b"", None
    hsh = dhash(im)
    w, h = im.size
    s = min(1.0, LONG_EDGE / max(w, h))
    nw, nh = round(w * s), round(h * s)
    if s < 1:
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q, subsampling=0)
    return i, hsh, b.getvalue(), scale_row(r, f"imgs/{i:06d}.jpg", w, h, nw, nh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--dev", type=float, default=0.012)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    held = [json.loads(x)["image"] for x in open(a.held_out)]
    held_set, t0 = set(held), time.time()
    rows = [r for p in a.data for r in map(json.loads, open(p)) if r.get("boxes")]
    st: dict[str, Any] = {"rows": len(rows), "held_out": len(held), "max_hamming": a.max_hamming}
    jobs = [r for r in rows if r["image"] not in held_set and bucket(r["image"]) >= 0.04]
    st["same_image_dropped"] = len(rows) - len(jobs)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "dev": 0, "near_duplicate_dropped": 0, "unreadable": 0}
    with cf.ProcessPoolExecutor(a.workers) as ex, tarfile.open(out / "imgs.tar", "w") as tar, \
            open(out / "train.jsonl", "w") as ftr, open(out / "dev.jsonl", "w") as fdev:
        refs = np.stack(list(ex.map(_hash, held, chunksize=16)))
        for i, hsh, jpg, row in ex.map(_pack, ((i, r, a.quality) for i, r in enumerate(jobs)), chunksize=16):
            if row is None:
                n["unreadable"] += 1
                continue
            if min_hamming(hsh, refs) <= a.max_hamming:
                n["near_duplicate_dropped"] += 1
                continue
            ti = tarfile.TarInfo(row["image"])
            ti.size = len(jpg)
            tar.addfile(ti, io.BytesIO(jpg))
            dev = bucket(jobs[i]["image"]) < 0.04 + a.dev
            n["dev" if dev else "train"] += 1
            (fdev if dev else ftr).write(json.dumps(row) + "\n")
            if i % 1000 == 0:
                print(json.dumps({"done": i, "of": len(jobs), "min": round((time.time() - t0) / 60, 1), **n}), flush=True)
    st.update(n, minutes=round((time.time() - t0) / 60, 1))
    (out / "stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
