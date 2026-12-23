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
  pack_grounder_dataset.py --groundcua DIR --base-archive OLD.tar.gz --out NEW.tar.gz [--pairs 14] [--against REF]
  pack_grounder_dataset.py --mix-report PACK [--against REF] [--train-pairs 8]
DIR is a GroundCUA checkout with data/<App>/<sha>.json and images/<App>/<sha>.png.

Mix report (run it before any Kaggle push): per-source shares and a label-length histogram (words per
label) of the pairs the trainer will see, i.e. after its per-screen cap (OBUNTU_GROUNDER_PAIRS_PER_SCREEN),
next to the val set's histogram, and exits 2 if the train label-length mix is further than --max-val-shift
(total-variation distance) from val's, which is what the grounder is scored on. v5 lost 9 points to such a
shift (pack v2 kept the longest labels: TV 0.48; pack v3, a random sample: TV 0.05). With --against REF it
also prints REF's mix and the distance to it, for information.
PACK and REF may be a .tar.gz archive, an extracted directory, or a manifest.json.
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


LENGTH_BUCKETS = ("1", "2", "3-4", "5-8", "9+")


def length_bucket(text: str) -> str:
    n = len(text.split())
    return "1" if n <= 1 else "2" if n == 2 else "3-4" if n <= 4 else "5-8" if n <= 8 else "9+"


def source_of(app: str) -> str:
    """"groundcua/Inkscape" -> "groundcua", "osatlas/linux" -> "osatlas"."""
    return (app or "unknown").split("/")[0]


def load_manifest(path: pathlib.Path) -> dict[str, Any]:
    """manifest.json from a pack: a .tar.gz (scanned to its manifest member), an extracted dir, or the file itself."""
    if path.is_dir():
        path = path / "manifest.json"
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if member.name == "manifest.json":
                f = tf.extractfile(member)
                assert f is not None
                return json.load(f)
    raise SystemExit(f"no manifest.json in {path}")


def _share(counts: dict[str, int], keys: Iterable[str]) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {k: round(counts.get(k, 0) / total, 4) for k in keys}


def tv_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Total-variation distance between two share dicts (0 = same mix, 1 = disjoint)."""
    return round(0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)), 4)


def mix_report(manifest: dict[str, Any], train_pairs: int) -> dict[str, Any]:
    """Mix of the training pairs as the trainer sees them (first `train_pairs` of each screen; 0 = all) and of val."""
    src_screens: dict[str, int] = {}
    src_pairs: dict[str, int] = {}
    train_len: dict[str, int] = {}
    val_len: dict[str, int] = {}
    for r in manifest.get("train", []):
        pairs = (r.get("pairs") or [])[: train_pairs or None]
        src = source_of(r.get("app", ""))
        src_screens[src] = src_screens.get(src, 0) + 1
        src_pairs[src] = src_pairs.get(src, 0) + len(pairs)
        for text, _ in pairs:
            b = length_bucket(str(text))
            train_len[b] = train_len.get(b, 0) + 1
    for r in manifest.get("val", []):
        for text, _ in r.get("pairs") or []:
            b = length_bucket(str(text))
            val_len[b] = val_len.get(b, 0) + 1
    train_share = _share(train_len, LENGTH_BUCKETS)
    val_share = _share(val_len, LENGTH_BUCKETS)
    sources = sorted(src_pairs, key=lambda k: -src_pairs[k])
    return {
        "train_screens": sum(src_screens.values()),
        "train_pairs": sum(src_pairs.values()),
        "val_pairs": sum(val_len.values()),
        "pairs_per_screen_cap": train_pairs,
        "source_pair_share": _share(src_pairs, sources),
        "source_screens": {k: src_screens[k] for k in sources},
        "train_label_words": train_share,
        "val_label_words": val_share,
        "train_vs_val_length_tv": tv_distance(train_share, val_share),
    }


def compare_mix(cur: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
    return {
        "length_tv_vs_ref": tv_distance(cur["train_label_words"], ref["train_label_words"]),
        "source_tv_vs_ref": tv_distance(cur["source_pair_share"], ref["source_pair_share"]),
    }


def format_mix(name: str, rep: dict[str, Any]) -> str:
    lines = [f"{name}: {rep['train_screens']} train screens, {rep['train_pairs']} train pairs "
             f"(cap {rep['pairs_per_screen_cap'] or 'none'}/screen), {rep['val_pairs']} val pairs"]
    lines.append("  sources (share of train pairs): " + ", ".join(f"{k} {v:.1%}" for k, v in rep["source_pair_share"].items()))
    lines.append("  label words   " + "  ".join(f"{b:>5}" for b in LENGTH_BUCKETS))
    for split in ("train", "val"):
        h = rep[f"{split}_label_words"]
        lines.append(f"  {split:<12}  " + "  ".join(f"{h[b]:>5.1%}" for b in LENGTH_BUCKETS))
    lines.append(f"  train-vs-val length TV distance: {rep['train_vs_val_length_tv']:.3f}")
    return "\n".join(lines)


def run_mix_report(pack: pathlib.Path, against: pathlib.Path | None, train_pairs: int, max_shift: float) -> int:
    cur = mix_report(load_manifest(pack), train_pairs)
    print(format_mix(str(pack), cur), flush=True)
    out: dict[str, Any] = {"mix": cur}
    rc = 0
    if cur["train_vs_val_length_tv"] > max_shift:
        print(f"MIX SHIFT: train label lengths are {cur['train_vs_val_length_tv']:.3f} (TV) from val's, "
              f"over the {max_shift} limit; fix the pack before training", flush=True)
        rc = 2
    if against is not None:
        ref = mix_report(load_manifest(against), train_pairs)
        print(format_mix(str(against), ref), flush=True)
        cmp = compare_mix(cur, ref)
        out.update(ref_mix=ref, **cmp)
        print(f"vs ref: label-length TV {cmp['length_tv_vs_ref']:.3f}, source TV {cmp['source_tv_vs_ref']:.3f}", flush=True)
    print(json.dumps(out), flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groundcua", type=pathlib.Path)
    ap.add_argument("--base-archive", type=pathlib.Path,
                    help="existing obuntu_grounder_linux.tar.gz: its val set and non-GroundCUA train screens are kept")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--mix-report", type=pathlib.Path, metavar="PACK", help="only print PACK's mix report, pack nothing")
    ap.add_argument("--against", type=pathlib.Path, metavar="REF", help="reference pack for the mix report (e.g. the v3 run's)")
    ap.add_argument("--train-pairs", type=int, default=8,
                    help="the trainer's per-screen pair cap the report applies (OBUNTU_GROUNDER_PAIRS_PER_SCREEN; 0 = none)")
    ap.add_argument("--max-val-shift", type=float, default=0.15,
                    help="exit 2 if the train label-length mix is further than this (TV distance) from val's")
    ap.add_argument("--pairs", type=int, default=14)
    ap.add_argument("--max-screens", type=int, default=0, help="cap on new GroundCUA screens (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.mix_report is not None:
        return run_mix_report(a.mix_report, a.against, a.train_pairs, a.max_val_shift)
    if a.groundcua is None or a.base_archive is None or a.out is None:
        ap.error("--groundcua, --base-archive and --out are required to pack")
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
    return run_mix_report(a.out, a.against, a.train_pairs, a.max_val_shift)


if __name__ == "__main__":
    sys.exit(main())
