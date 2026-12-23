#!/usr/bin/env python3
"""Pack the from-scratch grounder's Kaggle dataset: GroundCUA screens (MIT) + an existing archive.

The first archive used 4.2k of GroundCUA's ~56k screens; the grounder plateaued at ~27% unseen-app
accuracy while train loss kept falling, i.e. it is data-limited. This packer adds every local GroundCUA
screen that is NOT from a held-out app, keeps the existing archive's other training screens (OS-Atlas,
Jedi), and copies its held-out-app validation set byte-for-byte so new runs are scored on exactly the
same pairs as before.

Output layout (what grounder_scratch_train.load_from_tar_archive / load_from_extracted_dir read):
  manifest.json  {"train": [{"img", "app", "pairs": [[text, [x0, y0, x1, y1] normalised]]}], "val": [...]}
  imgs/NNNNNN.jpg   640x384 RGB JPEGs

Usage:
  pack_grounder_dataset.py --groundcua DIR --base-archive OLD.tar.gz --out NEW.tar.gz [--pairs 14]
DIR is a GroundCUA checkout with data/<App>/<sha>.json and images/<App>/<sha>.png.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import pathlib
import random
import sys
import tarfile
import time
import zlib
from typing import Any, Iterable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grounder_scratch_train import IMG_H, IMG_W, is_held_out_app  # noqa: E402

EVAL_MARKERS = (".EVAL_ONLY", "EVAL_ONLY")
MIN_TEXT = 2
MAX_TEXT = 120


def refuse_eval_tree(path: pathlib.Path) -> None:
    p = path.resolve()
    for d in [p if p.is_dir() else p.parent, *p.parents]:
        if any((d / m).exists() for m in EVAL_MARKERS):
            raise SystemExit(f"refusing input under an EVAL_ONLY tree: {path}")


def screen_pairs(elements: list[dict[str, Any]], width: float, height: float, limit: int) -> list[list[Any]]:
    """GroundCUA elements -> up to `limit` deduplicated [text, normalised box] pairs: a seeded random sample, in random order."""
    seen: set[str] = set()
    out: list[tuple[str, list[float]]] = []
    for el in elements:
        text = " ".join(str(el.get("text") or "").split())
        box = el.get("bbox") or []
        if not (MIN_TEXT <= len(text) <= MAX_TEXT) or len(box) != 4 or width <= 0 or height <= 0:
            continue
        key = text.lower()
        if key in seen:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        x0, x1 = sorted((max(0.0, x0), min(width, x1)))
        y0, y1 = sorted((max(0.0, y0), min(height, y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        seen.add(key)
        out.append((text, [round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)]))
    # A random sample, not the longest texts: keeping the longest made training ~all long descriptions while most
    # held-out pairs are short labels, and the grounder fell from 27.2% to 18.1% (v5, 2026-12-23).
    # Shuffled, so the trainer's own first-N cap (OBUNTU_GROUNDER_PAIRS_PER_SCREEN) is also a fair sample.
    random.Random(zlib.crc32("\n".join(t for t, _ in out).encode())).shuffle(out)
    return [[t, b] for t, b in out[:limit]]


def encode_jpeg(png_path: pathlib.Path) -> tuple[bytes, int, int]:
    from PIL import Image
    with Image.open(png_path) as im:
        w, h = im.size
        buf = io.BytesIO()
        im.convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=88)
    return buf.getvalue(), w, h


def groundcua_screens(root: pathlib.Path) -> Iterable[tuple[str, pathlib.Path, list[dict[str, Any]]]]:
    for jf in sorted((root / "data").glob("*/*.json")):
        app = jf.parent.name
        img = root / "images" / app / (jf.stem + ".png")
        if img.is_file():
            try:
                elements = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(elements, list):
                yield app, img, elements


def _pack_one(args: tuple[str, str, list[dict[str, Any]], int]) -> tuple[str, bytes, list] | None:
    app, img, elements, limit = args
    try:
        jpg, w, h = encode_jpeg(pathlib.Path(img))
    except Exception:  # noqa: BLE001 - unreadable image: skip
        return None
    pairs = screen_pairs(elements, w, h, limit)
    return (app, jpg, pairs) if pairs else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groundcua", type=pathlib.Path, required=True)
    ap.add_argument("--base-archive", type=pathlib.Path, required=True,
                    help="existing obuntu_grounder_linux.tar.gz: its val set and non-GroundCUA train screens are kept")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--pairs", type=int, default=14)
    ap.add_argument("--max-screens", type=int, default=0, help="cap on new GroundCUA screens (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    refuse_eval_tree(a.groundcua)

    t0 = time.time()
    old = tarfile.open(a.base_archive, "r:gz")
    old_manifest = json.load(old.extractfile("manifest.json"))
    val_imgs = {r["img"] for r in old_manifest["val"]}

    manifest: dict[str, list] = {"train": [], "val": []}
    n = 0
    tmp = a.out.with_suffix(".partial")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as out:
        def add(data: bytes) -> str:
            nonlocal n
            n += 1
            name = f"imgs/{n:06d}.jpg"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
            return name

        # 1. held-out validation set, byte-for-byte
        for r in old_manifest["val"]:
            manifest["val"].append({"img": add(old.extractfile(r["img"]).read()), "app": r["app"], "pairs": r["pairs"]})
        # 2. existing non-GroundCUA training screens (OS-Atlas, Jedi): GroundCUA is re-packed in full below
        kept = 0
        for r in old_manifest["train"]:
            if r["app"].startswith("groundcua/") or r["img"] in val_imgs:
                continue
            manifest["train"].append({"img": add(old.extractfile(r["img"]).read()), "app": r["app"], "pairs": r["pairs"]})
            kept += 1
        # 3. every GroundCUA screen from a non-held-out app
        jobs = ((app, str(img), els, a.pairs) for app, img, els in groundcua_screens(a.groundcua)
                if not is_held_out_app(app))
        added = 0
        with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
            for res in ex.map(_pack_one, jobs, chunksize=16):
                if res is None:
                    continue
                app, jpg, pairs = res
                manifest["train"].append({"img": add(jpg), "app": f"groundcua/{app}", "pairs": pairs})
                added += 1
                if a.max_screens and added >= a.max_screens:
                    break
                if added % 2000 == 0:
                    print(json.dumps({"groundcua_screens": added, "min": round((time.time() - t0) / 60, 1)}), flush=True)
        data = json.dumps(manifest).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(data)
        out.addfile(info, io.BytesIO(data))
    tmp.replace(a.out)
    held_out_in_train = sum(is_held_out_app(r["app"]) for r in manifest["train"])
    rep = {"train_screens": len(manifest["train"]), "train_pairs": sum(len(r["pairs"]) for r in manifest["train"]),
           "val_screens": len(manifest["val"]), "val_pairs": sum(len(r["pairs"]) for r in manifest["val"]),
           "kept_from_base": kept, "groundcua_added": added, "held_out_in_train": held_out_in_train,
           "bytes": a.out.stat().st_size, "minutes": round((time.time() - t0) / 60, 1)}
    print(json.dumps(rep), flush=True)
    if held_out_in_train:
        raise SystemExit("held-out app leaked into train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
