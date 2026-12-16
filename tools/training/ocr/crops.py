#!/usr/bin/env python3
"""Cut single-line text crops out of the screen-element box data (tools/datasets/screen_boxes.py output).

    crops.py --boxes boxes-groundcua.jsonl [boxes-osatlas.jsonl ...] --split val|train --out DIR [--per-screen 8]

Split by screenshot (the same path hash the detector uses, so a screen is never in both).
Writes DIR/crops.npz-like shards: DIR/NNN.pkl = list of (uint8 HxW grayscale at height 32, text, screen_hash)
and DIR/meta.json. Only boxes whose label plausibly is ONE visible line are kept.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import pickle
import random
import sys

H = 32
MAXW = 320
CHARSET = ("".join(chr(c) for c in range(32, 127)) + "£€°•…–—’‘“”éèàüöäñç©®™×·")  # British English + common UI glyphs
_OK = set(CHARSET)


def is_val(image: str, val_frac: float = 0.04) -> bool:
    return int(hashlib.sha1(image.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < val_frac


def plausible(text: str, w: int, h: int) -> bool:
    """One visible line of text: printable, short, and about the right width for its length."""
    t = text.strip()
    if not (1 <= len(t) <= 48) or any(c not in _OK for c in t):
        return False
    if h < 9 or h > 64 or w < 6:
        return False
    per = w / max(1.0, h) / len(t)       # character widths in units of box height
    return 0.28 <= per <= 1.15


def crop_array(img, box, pad: int = 2):
    """Grayscale crop with a few px of context, resized to height H keeping aspect (width capped)."""
    from PIL import Image
    import numpy as np
    x0, y0, x1, y1 = box
    c = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad))).convert("L")
    w = max(4, round(c.width * H / c.height))
    c = c.resize((min(w, MAXW), H), Image.BICUBIC)
    return np.asarray(c, dtype=np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", nargs="+", required=True)
    ap.add_argument("--split", choices=("val", "train"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-screen", type=int, default=8)
    ap.add_argument("--max-screens", type=int, default=0)
    ap.add_argument("--shard", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from PIL import Image
    rng = random.Random(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf, shard, n, screens = [], 0, 0, 0
    for bf in a.boxes:
        for line in open(bf):
            r = json.loads(line)
            if is_val(r["image"]) != (a.split == "val"):
                continue
            if a.max_screens and screens >= a.max_screens:
                break
            cands = [b for b in r["boxes"] if b[5] and plausible(b[5], b[2] - b[0], b[3] - b[1])]
            if not cands:
                continue
            rng.shuffle(cands)
            try:
                img = Image.open(r["image"]).convert("RGB")
            except OSError:
                continue
            screens += 1
            sh = hashlib.sha1(r["image"].encode()).hexdigest()[:10]
            seen = set()
            for b in cands[: a.per_screen]:
                if b[5] in seen:
                    continue
                seen.add(b[5])
                buf.append((crop_array(img, b[:4]), b[5].strip(), sh))
                n += 1
            if len(buf) >= a.shard:
                pickle.dump(buf, open(out / f"{shard:03d}.pkl", "wb"))
                buf, shard = [], shard + 1
    if buf:
        pickle.dump(buf, open(out / f"{shard:03d}.pkl", "wb"))
    (out / "meta.json").write_text(json.dumps({"split": a.split, "crops": n, "screens": screens, "height": H}))
    print(json.dumps({"split": a.split, "crops": n, "screens": screens}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
