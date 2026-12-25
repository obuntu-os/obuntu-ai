#!/usr/bin/env python3
"""Mine extra TRAIN-split UI text crops for Obuntu OCR. Never reads held-out screens or .EVAL_ONLY trees.

    mine_crops.py gnome --snapshots DIR --out DIR
    mine_crops.py boxes --boxes boxes.jsonl --split train --out DIR [--need wide,punct]
    mine_crops.py merge --base train-clean --extra DIR [DIR ...] --out DIR --deny val-clean
    mine_crops.py split --in train-v2 --fit train-v2-fit --dev dev-v2 --calib calib-v2.pkl --dev-frac 0.025 --seed 42
    mine_crops.py hashes --crops DIR --out hashes.json     # decontamination fingerprints of a crop dir

GNOME snapshots are stock Ubuntu screens with AT-SPI names. GroundCUA / OS-Atlas boxes use the same
screenshot hash split as crops.py (4 % held out). Every output crop is checked against --deny hashes.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import pickle
import sys

sys.path.insert(0, os.path.dirname(__file__))
from crops import CHARSET, H, crop_array, is_val, plausible  # noqa: E402

_OK = set(CHARSET)
WIDE_W = 192


def _eval_only(path: str) -> bool:
    p = pathlib.Path(path).resolve()
    for parent in (p, *p.parents):
        if (parent / ".EVAL_ONLY").exists() or (parent / "EVAL_ONLY").exists():
            return True
        if parent == parent.parent:
            break
    return False


def crop_hash(a) -> str:
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()


def load_deny(paths: list[str]) -> tuple[set[str], set[str]]:
    screens, crops = set(), set()
    for d in paths:
        if not d:
            continue
        dp = pathlib.Path(d)
        if not dp.exists():
            raise SystemExit(f"deny path does not exist: {d}")
        if _eval_only(d):
            raise SystemExit(f"refusing to read EVAL_ONLY path {d}")
        hp = dp / "hashes.json"
        if hp.is_file():
            meta = json.loads(hp.read_text())
            ms, mc = meta.get("screens", []), meta.get("crops", [])
            if not ms and not mc:
                raise SystemExit(f"deny hashes file is empty: {hp}")
            screens.update(ms)
            crops.update(mc)
            continue
        shards = sorted(glob.glob(d.rstrip("/") + "/*.pkl"))
        if not shards:
            raise SystemExit(f"deny directory has no hashes.json or .pkl shards: {d}")
        added = 0
        for f in shards:
            for a, _t, sh in pickle.load(open(f, "rb")):
                screens.add(sh)
                crops.add(crop_hash(a))
                added += 1
        if not added:
            raise SystemExit(f"deny directory shards contained zero crops: {d}")
    return screens, crops


def write_shards(rows, out: pathlib.Path, shard_size: int = 20000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.pkl"):
        old.unlink()
    n = 0
    shard = 0
    buf = []
    for row in rows:
        buf.append(row)
        n += 1
        if len(buf) >= shard_size:
            with open(out / f"{shard:03d}.pkl", "wb") as fh:
                pickle.dump(buf, fh)
            buf, shard = [], shard + 1
    if buf:
        with open(out / f"{shard:03d}.pkl", "wb") as fh:
            pickle.dump(buf, fh)
    (out / "meta.json").write_text(json.dumps({"crops": n, "height": H}))
    return n


def cmd_hashes(a) -> int:
    screens, crops = set(), set()
    n = 0
    for f in sorted(glob.glob(a.crops.rstrip("/") + "/*.pkl")):
        for arr, _t, sh in pickle.load(open(f, "rb")):
            screens.add(sh)
            crops.add(crop_hash(arr))
            n += 1
    pathlib.Path(a.out).write_text(json.dumps({"n": n, "screens": sorted(screens), "crops": sorted(crops)}))
    print(json.dumps({"n": n, "screens": len(screens), "crops": len(crops), "out": a.out}))
    return 0


def _keep_text(text: str, w: int, h: int) -> str | None:
    t = " ".join(str(text).split())
    if not t or any(c not in _OK for c in t):
        return None
    if not plausible(t, w, h):
        return None
    return t


def cmd_gnome(a) -> int:
    from PIL import Image
    root = pathlib.Path(a.snapshots)
    if _eval_only(str(root)):
        raise SystemExit(f"refusing EVAL_ONLY snapshots {root}")
    deny_s, deny_c = load_deny(a.deny)
    rows, seen = [], set()
    n_json = 0
    for jp in sorted(root.glob("*.json")):
        if jp.name == "stats.json":
            continue
        png = jp.with_suffix(".png")
        if not png.is_file():
            continue
        if _eval_only(str(jp)) or _eval_only(str(png)):
            continue
        n_json += 1
        rec = json.loads(jp.read_text())
        try:
            img = Image.open(png).convert("RGB")
        except OSError:
            continue
        sh = hashlib.sha1(str(png).encode()).hexdigest()[:10]
        if sh in deny_s:
            continue
        for el in rec.get("elements") or []:
            name = el.get("name") or ""
            bb = el.get("bbox") or []
            if len(bb) != 4:
                continue
            x0, y0, x1, y1 = (int(v) for v in bb)
            w, h = x1 - x0, y1 - y0
            t = _keep_text(name, w, h)
            if not t:
                continue
            # dock / launcher icons: tall square boxes whose name is the app, not a text line
            if h >= 40 and w / max(1, h) < 1.4:
                continue
            arr = crop_array(img, (x0, y0, x1, y1), pad=2)
            key = (sh, t)
            if key in seen or crop_hash(arr) in deny_c:
                continue
            seen.add(key)
            rows.append((arr, t, sh))
    n = write_shards(rows, pathlib.Path(a.out))
    print(json.dumps({"source": "gnome", "screens": n_json, "crops": n, "denied_screens": len(deny_s)}))
    return 0


def _interesting(text: str, box_w: int, box_h: int, need: set[str]) -> bool:
    if not need:
        return True
    nw = max(4, round(box_w * H / max(1, box_h)))
    flags = {
        "wide": nw >= WIDE_W or len(text) >= 18,
        "punct": any(c in text for c in ".,;:!?()[]{}@#_=&%$£€/\\'\"+-"),
        "path": ("/" in text) or text.startswith("~") or ("\\" in text),
        "multi": " " in text.strip(),
    }
    return any(flags.get(k, False) for k in need)


def cmd_boxes(a) -> int:
    from PIL import Image
    import random
    rng = random.Random(a.seed)
    deny_s, deny_c = load_deny(a.deny)
    need = {x.strip() for x in (a.need or "").split(",") if x.strip()}
    rows, screens = [], 0
    for bf in a.boxes:
        if _eval_only(bf):
            raise SystemExit(f"refusing EVAL_ONLY boxes {bf}")
        for line in open(bf):
            r = json.loads(line)
            image = r["image"]
            if _eval_only(image):
                continue
            if is_val(image) != (a.split == "val"):
                continue
            if a.split == "val":
                raise SystemExit("mine_crops.py boxes is train-only; refusing --split val")
            cands = []
            for b in r["boxes"]:
                if not b[5]:
                    continue
                t = _keep_text(b[5], b[2] - b[0], b[3] - b[1])
                if t and _interesting(t, b[2] - b[0], b[3] - b[1], need):
                    cands.append((b, t))
            if not cands:
                continue
            rng.shuffle(cands)
            try:
                img = Image.open(image).convert("RGB")
            except OSError:
                continue
            screens += 1
            sh = hashlib.sha1(image.encode()).hexdigest()[:10]
            if sh in deny_s:
                continue
            seen = set()
            for b, t in cands[: a.per_screen]:
                if t in seen:
                    continue
                seen.add(t)
                # detector-like pad jitter on TRAIN screens only
                pad = rng.choice((0, 1, 2, 2, 3, 4))
                arr = crop_array(img, b[:4], pad=pad)
                if crop_hash(arr) in deny_c:
                    continue
                rows.append((arr, t, sh))
            if a.max_screens and screens >= a.max_screens:
                break
    n = write_shards(rows, pathlib.Path(a.out))
    print(json.dumps({"source": "boxes", "split": a.split, "screens": screens, "crops": n, "need": sorted(need)}))
    return 0


def cmd_merge(a) -> int:
    deny_s, deny_c = load_deny(a.deny)
    seen = set()
    rows = []
    for d in [a.base, *a.extra]:
        if _eval_only(d):
            raise SystemExit(f"refusing EVAL_ONLY crops {d}")
        for f in sorted(glob.glob(d.rstrip("/") + "/*.pkl")):
            for arr, t, sh in pickle.load(open(f, "rb")):
                if sh in deny_s or crop_hash(arr) in deny_c:
                    continue
                key = (sh, t)
                if key in seen:
                    continue
                seen.add(key)
                rows.append((arr, t, sh))
    n = write_shards(rows, pathlib.Path(a.out))
    print(json.dumps({"merged": n, "denied_screens": len(deny_s), "denied_crops": len(deny_c)}))
    return 0


def cmd_split(a) -> int:
    """Deterministic screen-level train/dev split plus optional width-stratified calibration shard."""
    import random
    src = pathlib.Path(a.src)
    if not src.exists():
        raise SystemExit(f"input crop directory does not exist: {a.src}")
    if _eval_only(a.src):
        raise SystemExit(f"refusing EVAL_ONLY crops {a.src}")
    shards = sorted(glob.glob(a.src.rstrip("/") + "/*.pkl"))
    if not shards:
        raise SystemExit(f"input crop directory has no .pkl shards: {a.src}")
    deny_s, deny_c = load_deny(a.deny)
    fit, dev = [], []
    for f in shards:
        with open(f, "rb") as fh:
            rows = pickle.load(fh)
        for arr, t, sh in rows:
            if sh in deny_s or crop_hash(arr) in deny_c:
                continue
            bucket = int(hashlib.sha1((f"dev2:{sh}").encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            (dev if bucket < a.dev_frac else fit).append((arr, t, sh))
    if not fit and not dev:
        raise SystemExit(f"input crop directory yielded zero usable crops: {a.src}")
    n_fit = write_shards(fit, pathlib.Path(a.fit))
    n_dev = write_shards(dev, pathlib.Path(a.dev))
    n_cal = 0
    if a.calib and fit:
        rng = random.Random(a.seed)
        short = [r for r in fit if r[0].shape[1] < 100]
        mid = [r for r in fit if 100 <= r[0].shape[1] < 200]
        wide = [r for r in fit if r[0].shape[1] >= 200]
        per = [a.calib_samples // 3, a.calib_samples // 3, a.calib_samples - 2 * (a.calib_samples // 3)]
        calib = []
        for grp, want in zip((short, mid, wide), per):
            if grp:
                calib.extend(rng.sample(grp, min(want, len(grp))))
        rng.shuffle(calib)
        cp = pathlib.Path(a.calib)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "wb") as fh:
            pickle.dump(calib, fh)
        n_cal = len(calib)
    print(json.dumps({"fit": n_fit, "fit_screens": len({sh for _, _, sh in fit}),
                      "dev": n_dev, "dev_screens": len({sh for _, _, sh in dev}), "calib": n_cal}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hashes")
    h.add_argument("--crops", required=True)
    h.add_argument("--out", required=True)
    g = sub.add_parser("gnome")
    g.add_argument("--snapshots", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--deny", nargs="*", default=[])
    b = sub.add_parser("boxes")
    b.add_argument("--boxes", nargs="+", required=True)
    b.add_argument("--split", choices=("train",), default="train")
    b.add_argument("--out", required=True)
    b.add_argument("--deny", nargs="*", default=[])
    b.add_argument("--need", default="wide,punct,path,multi")
    b.add_argument("--per-screen", type=int, default=6)
    b.add_argument("--max-screens", type=int, default=0)
    b.add_argument("--seed", type=int, default=1)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--extra", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--deny", nargs="*", default=[])
    sp = sub.add_parser("split")
    sp.add_argument("--in", dest="src", required=True)
    sp.add_argument("--fit", required=True)
    sp.add_argument("--dev", required=True)
    sp.add_argument("--dev-frac", type=float, default=0.025)
    sp.add_argument("--calib", default="")
    sp.add_argument("--calib-samples", type=int, default=400)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--deny", nargs="*", default=[])
    a = ap.parse_args(argv)
    return {"hashes": cmd_hashes, "gnome": cmd_gnome, "boxes": cmd_boxes, "merge": cmd_merge, "split": cmd_split}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
