#!/usr/bin/env python3
"""Generate clean synthetic spatial-relation QA and multi-scale zoomed-crop grounding data.

Uses ONLY MIT GroundCUA training apps (strictly excluding `actor_data.HELD_OUT_APPS`) and
enforces `.EVAL_ONLY` guards via `decontam.guard_paths`. Never touches any benchmark directory.

Two synthetic task families that directly strengthen pro-app & spatial grounding:
  1. Relative spatial-relation grounding ("click the button directly to the right of X",
     "select the element immediately below Y", "click the item between A and B").
  2. Multi-scale native-resolution zoomed crops (`1024x666` and `640x416` jittered crops around
     compact controls/icons) so Vision Actors learn razor-sharp Stage-2/Stage-3 GroundCascade.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import sys
from typing import Any

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools/datasets"))

import actor_data as AD  # noqa: E402
from decontam import guard_paths  # noqa: E402


def box_center(bbox: list[float] | list[int]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def find_spatial_pairs(elements: list[dict[str, Any]], max_pairs: int = 8) -> list[dict[str, Any]]:
    """Find unambiguous nearest-neighbor spatial relationships between elements on one screen.

    Each returned item has: `target`, `anchor` (or `anchor2` for `between`), `relation`, `instruction`.
    Only emits a relation when `target` is strictly closer than any competing element in that
    direction cone, preventing ambiguous ground truth.
    """
    named = [e for e in elements if e.get("name") and len(e["name"]) >= 2 and len(e["name"]) <= 36]
    if len(named) < 2:
        return []
    # Deduplicate anchor names so anchors are uniquely identifiable on screen
    counts: dict[str, int] = {}
    for e in named:
        k = e["name"].lower()
        counts[k] = counts.get(k, 0) + 1
    unique_anchors = [e for e in named if counts[e["name"].lower()] == 1]

    out: list[dict[str, Any]] = []
    seen_targets: set[tuple[int, int, str]] = set()
    for anc in unique_anchors:
        ax0, ay0, ax1, ay1 = anc["bbox"]
        acx, acy = box_center(anc["bbox"])
        aw, ah = max(8.0, ax1 - ax0), max(8.0, ay1 - ay0)
        for rel in ("right", "left", "below", "above"):
            cands: list[tuple[float, dict[str, Any]]] = []
            for el in elements:
                if el is anc:
                    continue
                bx0, by0, bx1, by1 = el["bbox"]
                bcx, bcy = box_center(el["bbox"])
                dx, dy = bcx - acx, bcy - acy
                if rel == "right":
                    if bx0 < ax1 - 4 or dx <= 8 or abs(dy) > max(ah * 0.9, 28.0) or dx > 320:
                        continue
                    dist = math.hypot(bx0 - ax1, dy * 1.5)
                elif rel == "left":
                    if bx1 > ax0 + 4 or dx >= -8 or abs(dy) > max(ah * 0.9, 28.0) or -dx > 320:
                        continue
                    dist = math.hypot(ax0 - bx1, dy * 1.5)
                elif rel == "below":
                    if by0 < ay1 - 4 or dy <= 8 or abs(dx) > max(aw * 0.9, 48.0) or dy > 220:
                        continue
                    dist = math.hypot(dx * 1.5, by0 - ay1)
                else:
                    if by1 > ay0 + 4 or dy >= -8 or abs(dx) > max(aw * 0.9, 48.0) or -dy > 220:
                        continue
                    dist = math.hypot(dx * 1.5, ay0 - by1)
                cands.append((dist, el))
            if not cands:
                continue
            cands.sort(key=lambda t: t[0])
            best_d, tgt = cands[0]
            if len(cands) > 1 and cands[1][0] < best_d + 14.0:
                continue  # ambiguous tie
            key = (tgt["bbox"][0], tgt["bbox"][1], rel)
            if key in seen_targets:
                continue
            seen_targets.add(key)
            role = tgt.get("role") or "element"
            phrase = {
                "right": f"the {role} directly to the right of '{anc['name']}'",
                "left": f"the {role} directly to the left of '{anc['name']}'",
                "below": f"the {role} directly below '{anc['name']}'",
                "above": f"the {role} directly above '{anc['name']}'",
            }[rel]
            out.append({"target": tgt, "anchor": anc, "relation": rel, "instruction": f"Click {phrase}"})
            if len(out) >= max_pairs:
                return out
    return out


def make_jittered_crop(
    bbox: list[float] | list[int],
    w: int,
    h: int,
    crop_w: int,
    crop_h: int,
    rng: random.Random,
) -> tuple[tuple[int, int, int, int], tuple[int, int]] | None:
    """Compute a jittered native-res crop containing `bbox` and return (crop_box, norm_pt_1000)."""
    cw, ch = min(w, crop_w), min(h, crop_h)
    tx, ty = box_center(bbox)
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if bw > cw * 0.7 or bh > ch * 0.7:
        return None
    jx = rng.uniform(-cw * 0.28, cw * 0.28)
    jy = rng.uniform(-ch * 0.28, ch * 0.28)
    x0 = max(0, min(w - cw, int(round(tx + jx - cw / 2.0))))
    y0 = max(0, min(h - ch, int(round(ty + jy - ch / 2.0))))
    x1, y1 = x0 + cw, y0 + ch
    # Guarantee target box center sits comfortably inside crop
    if not (x0 + 12 <= tx <= x1 - 12 and y0 + 12 <= ty <= y1 - 12):
        x0 = max(0, min(w - cw, int(round(tx - cw / 2.0))))
        y0 = max(0, min(h - ch, int(round(ty - ch / 2.0))))
        x1, y1 = x0 + cw, y0 + ch
    nx = round((tx - x0) / max(1, cw) * 1000)
    ny = round((ty - y0) / max(1, ch) * 1000)
    return (x0, y0, x1, y1), (max(0, min(1000, nx)), max(0, min(1000, ny)))


def build_dataset(
    out_dir: pathlib.Path,
    *,
    apps_per: int = 8,
    max_spatial: int = 1200,
    max_crops: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    screens = AD.load_screens(rng, apps_per=apps_per, held_out=False)
    guard_paths([s["image"] for s in screens])

    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    n_spatial = n_crops = 0
    rng.shuffle(screens)

    for scr in screens:
        w, h = scr["w"], scr["h"]
        img_path = scr["image"]

        # 1. Synthetic relative spatial-relation grounding rows
        if n_spatial < max_spatial:
            pairs = find_spatial_pairs(scr["elements"], max_pairs=4)
            rng.shuffle(pairs)
            for p in pairs:
                if n_spatial >= max_spatial:
                    break
                px, py = AD.norm_pt(p["target"], w, h)
                rows.append({
                    "mode": "native",
                    "src": f"synth-spatial/{scr['app']}",
                    "image": img_path,
                    "user": AD.OWL_PROMPT.format(instr=p["instruction"]),
                    "answer": f"({px}, {py})",
                })
                n_spatial += 1

        # 2. Multi-scale native-res zoomed crop grounding rows
        if n_crops < max_crops and max(w, h) >= 1200:
            small_cands = [
                e for e in scr["unique"]
                if (e["bbox"][2] - e["bbox"][0]) <= 120 or (e["bbox"][3] - e["bbox"][1]) <= 36
            ] or scr["unique"]
            rng.shuffle(small_cands)
            im: Image.Image | None = None
            for tgt in small_cands[:3]:
                if n_crops >= max_crops:
                    break
                cw, ch = rng.choice([(1024, 666), (640, 416)])
                res = make_jittered_crop(tgt["bbox"], w, h, cw, ch, rng)
                if res is None:
                    continue
                crop_box, (nx, ny) = res
                if im is None:
                    im = Image.open(img_path).convert("RGB")
                digest = hashlib.sha1(f"{img_path}:{crop_box}:{tgt['name']}".encode()).hexdigest()[:14]
                crop_path = crops_dir / f"{digest}.jpg"
                if not crop_path.exists():
                    im.crop(crop_box).save(crop_path, format="JPEG", quality=92)
                instr = rng.choice(AD.GOALS).format(n=tgt["name"])
                rows.append({
                    "mode": "native",
                    "src": f"synth-crop/{scr['app']}",
                    "image": str(crop_path),
                    "user": AD.OWL_PROMPT.format(instr=instr),
                    "answer": f"({nx}, {ny})",
                })
                n_crops += 1

    rng.shuffle(rows)
    out_jsonl = out_dir / "synth_spatial_crops.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "screens": len(screens),
        "spatial_rows": n_spatial,
        "crop_rows": n_crops,
        "total_rows": len(rows),
        "out": str(out_jsonl),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--apps-per", type=int, default=8)
    ap.add_argument("--max-spatial", type=int, default=1200)
    ap.add_argument("--max-crops", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    print(json.dumps(build_dataset(a.out, apps_per=a.apps_per, max_spatial=a.max_spatial, max_crops=a.max_crops, seed=a.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
