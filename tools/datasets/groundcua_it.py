#!/usr/bin/env python3
"""GRPO / SFT rows for the vision actor from GroundCUA's instruction-tuning set (MIT, ServiceNow/GroundCUA).

    groundcua_it.py --it DIR/groundcua_data --groundcua DIR/GroundCUA --eval-dir ~/obuntu-models/benchmarks \
        --out ~/obuntu-models/groundcua-it-rows [--n 6000] [--dev 800] [--crop-frac 0.4] [--workers 6]

Writes train.jsonl (apps outside held_out_apps.HELD_OUT_APPS) and dev/dev.jsonl (held-out apps only, marked EVAL_ONLY:
an internal set for tuning, so the public benchmarks stay untouched until the final paired run). Each row is
    {"image", "instruction", "bbox": [x0, y0, x1, y1] in 0..1 of the view, "view": null | [px x0, y0, x1, y1],
     "kind", "app"}
`view` is the window the model is shown. The runtime's GroundCascade asks again on 1024 px and 512 px crops, so
--crop-frac of the training rows use such a crop (same shapes, target at a random place in it), not the full frame.

Decontamination: GroundCUA and UI-Vision come from the same group and share applications, and some screens are the
same capture under another file name, so content hashes and app names do not find the overlap. A screen is dropped
when its 256-bit difference hash is within --max-hamming bits of any image under --eval-dir (OSWorld-G, UI-Vision,
ScreenSpot-Pro). Evaluation files are only read to exclude rows. A row whose instruction equals an evaluation
instruction is dropped too.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Iterable

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training" / "actor"))
from decontam import is_eval_path, norm_text  # noqa: E402
from held_out_apps import HELD_OUT_APPS  # noqa: E402

# kind -> (file, share of the rows). Functional and spatial requests are where the actor is weakest.
SOURCES = {
    "functional": ("functional_instructions.json", 0.30),
    "functional_extra": ("functional_instructions_extra.json", 0.05),
    "spatial": ("spatial_data.json", 0.20),
    "description": ("direct_description_instructions.json", 0.15),
    "icon": ("direct_icon_instructions.json", 0.10),
    "misc": ("direct_miscellaneous_instructions.json", 0.10),
    "text": ("direct_text_instructions.json", 0.10),
}
HASH_W, HASH_H = 17, 16          # 16 x 16 horizontal gradients = 256 bits
CROP_WIDTHS = (1024, 512)        # bench_industry / runtime cascade: width, height = 0.65 * width
CROP_ASPECT = 0.65


def dhash(im: Any) -> np.ndarray:
    """256-bit difference hash as 4 uint64 (robust to re-encoding and rescaling)."""
    from PIL import Image
    a = np.asarray(im.convert("L").resize((HASH_W, HASH_H), Image.Resampling.BILINEAR), dtype=np.int16)
    return np.packbits(a[:, :-1] > a[:, 1:]).view(np.uint64)


def min_hamming(h: np.ndarray, refs: np.ndarray) -> int:
    if len(refs) == 0:
        return 256
    x = np.bitwise_xor(refs, h[None, :])
    return int(np.unpackbits(x.view(np.uint8), axis=1).sum(axis=1).min())


def norm_box(box: Iterable[float], w: float, h: float) -> list[float] | None:
    """Pixel box -> clamped 0..1 box; None when it is degenerate or covers so much that any click would hit."""
    b = [float(v) for v in box]
    if len(b) != 4 or w <= 0 or h <= 0:
        return None
    x0, x1 = max(0.0, b[0]) / w, min(float(w), b[2]) / w
    y0, y1 = max(0.0, b[1]) / h, min(float(h), b[3]) / h
    if (x1 - x0) * w < 4 or (y1 - y0) * h < 4 or (x1 - x0) * (y1 - y0) > 0.15:
        return None
    return [x0, y0, x1, y1]


def box_at(point: list[float], elements: list[dict[str, Any]]) -> list[float] | None:
    """Smallest annotated element containing the point (spatial rows carry a click point, not a box)."""
    x, y = point
    hits = [e["bbox"] for e in elements if len(e.get("bbox") or []) == 4
            and e["bbox"][0] <= x <= e["bbox"][2] and e["bbox"][1] <= y <= e["bbox"][3]]
    return min(hits, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if hits else None


def crop_view(box: list[float], w: int, h: int, crop_w: int, rng: random.Random) -> tuple[list[int], list[float]] | None:
    """A cascade-shaped window with the whole target at a random place in it: (pixel view, box in view coords)."""
    cw, ch = min(w, crop_w), min(h, int(crop_w * CROP_ASPECT))
    px = [box[0] * w, box[1] * h, box[2] * w, box[3] * h]
    lo_x, hi_x = max(0, int(np.ceil(px[2] - cw))), min(w - cw, int(px[0]))
    lo_y, hi_y = max(0, int(np.ceil(px[3] - ch))), min(h - ch, int(px[1]))
    if lo_x > hi_x or lo_y > hi_y:
        return None
    vx, vy = rng.randint(lo_x, hi_x), rng.randint(lo_y, hi_y)
    nb = norm_box([px[0] - vx, px[1] - vy, px[2] - vx, px[3] - vy], cw, ch)
    return ([vx, vy, vx + cw, vy + ch], nb) if nb else None


def pick(rows: list[dict[str, Any]], n: int, used: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Up to n rows, round-robin over apps, never two from one screen (`used` is shared between kinds)."""
    by_app: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_app[r["platform"]].append(r)
    for v in by_app.values():
        rng.shuffle(v)
    out: list[dict[str, Any]] = []
    apps = sorted(by_app)
    while apps and len(out) < n:
        rng.shuffle(apps)
        for app in list(apps):
            while by_app[app] and by_app[app][-1]["id"] in used:
                by_app[app].pop()
            if not by_app[app]:
                apps.remove(app)
                continue
            r = by_app[app].pop()
            used.add(r["id"])
            out.append(r)
            if len(out) >= n:
                break
    return out


def _hash_ref(ref: tuple[str, bytes | None]) -> np.ndarray | None:
    from PIL import Image
    try:
        with Image.open(io.BytesIO(ref[1]) if ref[1] else ref[0]) as im:
            return dhash(im)
    except Exception:  # noqa: BLE001 - not an image
        return None


def eval_refs(eval_dir: pathlib.Path) -> tuple[list[tuple[str, bytes | None]], set[str]]:
    """Images and instructions of the desktop benchmarks, for exclusion only."""
    import bench_industry as BI
    items = (BI.load_osworld_g(eval_dir / "osworld-g") + BI.load_ui_vision(eval_dir / "ui-vision")
             + BI.load_screenspot_pro(eval_dir / "screenspot-pro"))
    if not items:
        raise SystemExit(f"no evaluation images under {eval_dir}: refusing to build without decontamination")
    refs = {str(it.get("image") or f"mem-{i}"): it.get("image_bytes") for i, it in enumerate(items)}
    return list(refs.items()), {norm_text(it["instruction"]) for it in items}


def _resolve(job: tuple[dict[str, Any], str, str, str]) -> tuple[str, dict[str, Any] | None, np.ndarray | None]:
    """Row -> (status, record with the pixel size, image hash)."""
    from PIL import Image
    r, kind, img, ann = job
    try:
        with Image.open(img) as im:
            w, h = im.size
            hsh = dhash(im)
    except Exception:  # noqa: BLE001
        return "unreadable", None, None
    box = r.get("bbox")
    if not box:
        try:
            box = box_at(r["cordinate"], json.loads(pathlib.Path(ann).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            box = None
    nb = norm_box(box, w, h) if box else None
    if nb is None:
        return "bad-box", None, None
    return "ok", {"image": img, "instruction": " ".join(r["instruction"].split()), "bbox": nb, "view": None,
                  "kind": kind, "app": r["platform"], "size": [w, h]}, hsh


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--it", type=pathlib.Path, required=True, help="folder with *_instructions.json / spatial_data.json")
    ap.add_argument("--groundcua", type=pathlib.Path, required=True, help="GroundCUA checkout (data/ and images/)")
    ap.add_argument("--eval-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--dev", type=int, default=800)
    ap.add_argument("--crop-frac", type=float, default=0.4)
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    for p in (a.it, a.groundcua):
        if is_eval_path(p) or (p / ".EVAL_ONLY").exists():
            raise SystemExit(f"refusing to train on evaluation data: {p}")
    rng = random.Random(a.seed)
    used: dict[str, set[str]] = {"train": set(), "dev": set()}
    jobs: dict[str, list[tuple[dict[str, Any], str, str, str]]] = {"train": [], "dev": []}
    for kind, (name, share) in SOURCES.items():
        rows = [r for r in json.loads((a.it / name).read_text(encoding="utf-8"))
                if r.get("instruction") and 8 <= len(r["instruction"]) <= 360]
        for split, total in (("train", a.n), ("dev", a.dev)):
            part = [r for r in rows if (r["platform"] in HELD_OUT_APPS) == (split == "dev")]
            for r in pick(part, round(total * share), used[split], rng):
                jobs[split].append((r, kind, str(a.groundcua / "images" / r["platform"] / f"{r['id']}.png"),
                                    str(a.groundcua / "data" / r["platform"] / f"{r['id']}.json")))
        del rows
    refs, eval_texts = eval_refs(a.eval_dir)
    stats: dict[str, Any] = {"eval_images": len(refs), "max_hamming": a.max_hamming, "seed": a.seed}
    with ProcessPoolExecutor(a.workers) as ex:
        ref_h = [h for h in ex.map(_hash_ref, refs, chunksize=8) if h is not None]
        if len(ref_h) < 0.95 * len(refs):
            raise SystemExit(f"only {len(ref_h)} of {len(refs)} evaluation images could be hashed")
        ref_m = np.stack(ref_h)
        for split, js in jobs.items():
            c: collections.Counter[str] = collections.Counter()
            out_rows = []
            for status, rec, hsh in ex.map(_resolve, js, chunksize=8):
                if rec is None or hsh is None:
                    c[status] += 1
                elif min_hamming(hsh, ref_m) <= a.max_hamming:
                    c["near-eval-image"] += 1
                elif norm_text(rec["instruction"]) in eval_texts:
                    c["eval-text"] += 1
                else:
                    w, h = rec.pop("size")
                    if split == "train" and rng.random() < a.crop_frac:
                        cv = crop_view(rec["bbox"], w, h, rng.choice(CROP_WIDTHS), rng)
                        if cv:
                            rec["view"], rec["bbox"] = cv
                    rec["bbox"] = [round(v, 5) for v in rec["bbox"]]
                    out_rows.append(rec)
            rng.shuffle(out_rows)
            d = a.out / "dev" if split == "dev" else a.out
            d.mkdir(parents=True, exist_ok=True)
            if split == "dev":
                (d / "EVAL_ONLY").write_text("internal held-out-app set: tuning only, never training\n")
                (d / ".EVAL_ONLY").write_text("internal held-out-app set: tuning only, never training\n")
            (d / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))
            stats[split] = {"rows": len(out_rows), "dropped": dict(c), "apps": len({r["app"] for r in out_rows}),
                            "crops": sum(r["view"] is not None for r in out_rows),
                            "kinds": dict(collections.Counter(r["kind"] for r in out_rows))}
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
