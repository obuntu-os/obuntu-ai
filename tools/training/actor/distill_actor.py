#!/usr/bin/env python3
"""4B -> 2B distillation dataset builder, teacher/student miner, and offline top-k logit KD extractor.

Strictly decontaminated against ALL `.EVAL_ONLY` benchmarks under `--eval-dir` (OSWorld-G, UI-Vision,
ScreenSpot-Pro, ScreenSpot-v2, groundcua-dev) via 256-bit difference hash + normalised text matching,
and strictly excludes `tools/datasets/held_out_apps.py` (Anki, Blender, GIMP, Geany, Signal, VLC).

Subcommands:
  prepare   Build strictly decontaminated labeled_pool.jsonl, unlabeled_pool.jsonl, and pilot_clean.jsonl
            from GroundCUA-IT, GNOME VM, OS-Atlas Linux, synthetic spatial/crops, and Pilot JSON rows.
  mine      Run Student 2B scoring (`--mode student`), Teacher 4B verified top-k coordinate logit KD
            (`--mode teacher-kd`), or Teacher 4B 3-stage GroundCascade agreement-filtered pseudo-labeling
            (`--mode teacher-pseudo`) via llama-server. Resumable line-by-line.
  mix       Assemble the final SFT+KD train.jsonl, grpo_pool.jsonl, imatrix calib.txt, and mix-card.json.
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import io
import json
import math
import pathlib
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "datasets"))
sys.path.insert(0, str(REPO / "tools" / "training"))

import bench_industry as BI  # noqa: E402
import groundcua_it as GI  # noqa: E402
import make_imatrix as MI  # noqa: E402
from decontam import Decontaminator, guard_paths, is_eval_path, norm_text  # noqa: E402
from held_out_apps import HELD_OUT_APPS  # noqa: E402

HELD_OUT_KEYS = {h.split()[0].lower() for h in HELD_OUT_APPS}
OWL_PROMPT = BI.PROMPT_TMPL

# Emphasize functional, spatial, description, and icon instructions (where 2B lags 4B most).
DISTILL_IT_SOURCES = {
    "functional": ("functional_instructions.json", 0.32),
    "functional_extra": ("functional_instructions_extra.json", 0.06),
    "spatial": ("spatial_data.json", 0.22),
    "description": ("direct_description_instructions.json", 0.14),
    "icon": ("direct_icon_instructions.json", 0.10),
    "misc": ("direct_miscellaneous_instructions.json", 0.08),
    "text": ("direct_text_instructions.json", 0.08),
}


def is_held_out_app(app: str | None) -> bool:
    if not app:
        return False
    low = app.lower()
    if any(h.lower() == low for h in HELD_OUT_APPS):
        return True
    words = set("".join(ch if ch.isalnum() else " " for ch in low).split())
    return bool(words & HELD_OUT_KEYS)


def row_id(prefix: str, image: str, view: list[int] | None, instruction: str) -> str:
    payload = f"{prefix}|{image}|{view}|{instruction}".encode("utf-8")
    return f"{prefix}_{hashlib.sha1(payload).hexdigest()[:14]}"


def load_all_eval_refs(eval_dir: pathlib.Path) -> tuple[list[tuple[str, bytes | None]], set[str]]:
    """Collect ALL evaluation images and instructions across all 5 suites under `eval_dir`."""
    items: list[dict[str, Any]] = []
    for name, loader in (
        ("osworld-g", lambda p: BI.load_osworld_g(p)),
        ("ui-vision", lambda p: BI.load_ui_vision(p, limit_per_split=0)),
        ("screenspot-pro", lambda p: BI.load_screenspot_pro(p)),
        ("screenspot-v2", lambda p: BI.load_screenspot_v2(p)),
        ("groundcua-dev", lambda p: BI.load_groundcua_dev(p)),
    ):
        sub = eval_dir / name
        if sub.is_dir():
            loaded = loader(sub)
            items.extend(loaded)
    if not items:
        raise SystemExit(f"no evaluation images under {eval_dir}: refusing to build without decontamination")
    refs: dict[str, bytes | None] = {}
    for i, it in enumerate(items):
        key = str(it.get("image") or f"mem-{i}")
        if key not in refs:
            refs[key] = it.get("image_bytes")
    texts = {norm_text(str(it["instruction"])) for it in items if it.get("instruction")}
    return list(refs.items()), texts


def _dhash_path(path_str: str) -> tuple[str, np.ndarray | None, tuple[int, int] | None]:
    try:
        with Image.open(path_str) as im:
            return path_str, GI.dhash(im), im.size
    except Exception:  # noqa: BLE001
        return path_str, None, None


class ImageDecontamCache:
    """Batch-hash unique image paths once and cache (clean, (w, h))."""

    def __init__(self, ref_hashes: np.ndarray, max_hamming: int = 10, workers: int = 6):
        self.ref_hashes = ref_hashes
        self.max_hamming = max_hamming
        self.workers = workers
        self._cache: dict[str, tuple[bool, tuple[int, int] | None]] = {}

    def check_many(self, paths: list[str]) -> None:
        todo = sorted({p for p in paths if p and p not in self._cache})
        if not todo:
            return
        with ProcessPoolExecutor(self.workers) as ex:
            for p, hsh, sz in ex.map(_dhash_path, todo, chunksize=16):
                if hsh is None or sz is None or is_eval_path(p):
                    self._cache[p] = (False, None)
                else:
                    clean = GI.min_hamming(hsh, self.ref_hashes) > self.max_hamming
                    self._cache[p] = (clean, sz)

    def status(self, path_str: str) -> tuple[bool, tuple[int, int] | None]:
        if path_str not in self._cache:
            _, hsh, sz = _dhash_path(path_str)
            if hsh is None or sz is None or is_eval_path(path_str):
                self._cache[path_str] = (False, None)
            else:
                clean = GI.min_hamming(hsh, self.ref_hashes) > self.max_hamming
                self._cache[path_str] = (clean, sz)
        return self._cache[path_str]


def bbox_center_1000(bbox: list[float] | tuple[float, ...]) -> tuple[int, int]:
    cx = max(0, min(1000, round(0.5 * (bbox[0] + bbox[2]) * 1000.0)))
    cy = max(0, min(1000, round(0.5 * (bbox[1] + bbox[3]) * 1000.0)))
    return int(cx), int(cy)


def encode_image_b64(image_path: str | pathlib.Path, view: list[int] | None, max_edge: int = 1536,
                     image_format: str = "PNG") -> tuple[str, int, int]:
    """Open image, apply optional pixel `view` crop, resize to `max_edge`, return (b64, orig_w, orig_h)."""
    with Image.open(image_path) as src:
        im = src.convert("RGB")
    if view and len(view) == 4:
        im = im.crop(tuple(int(v) for v in view))
    orig_w, orig_h = im.size
    work = im.copy()
    work.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    if image_format == "JPEG":
        work.save(buf, format="JPEG", quality=85)
    else:
        work.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig_w, orig_h


def query_server_logprobs(
    server_url: str,
    b64: str,
    instruction: str,
    *,
    top_logprobs: int = 16,
    max_tokens: int = 24,
    temperature: float = 0.0,
    seed: int = 0,
    image_format: str = "PNG",
) -> tuple[str, list[dict[str, Any]], float]:
    """Call llama-server `/chat/completions` and return (reply, logprobs_content, digit_conf)."""
    url = server_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": "obuntu-actor",
        "temperature": temperature,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/{image_format.lower()};base64,{b64}"}},
                {"type": "text", "text": OWL_PROMPT.format(instr=instruction)},
            ],
        }],
    }).encode("utf-8")
    data = BI.post_json_retry(url, body, timeout=180)
    ch = data["choices"][0]
    reply = str(ch["message"]["content"] or "").strip()
    lp_content = list((ch.get("logprobs") or {}).get("content") or [])
    conf = BI.digit_confidence(lp_content)
    return reply, lp_content, conf


def map_logprobs_to_student_ids(
    reply: str,
    lp_content: list[dict[str, Any]],
    tokenizer: Any,
    max_k: int = 16,
) -> list[list[list[float]]] | None:
    """Map llama-server `logprobs.content` token strings to unpruned student HF token IDs.

    Returns a list aligned 1:1 with `tokenizer.encode(reply, add_special_tokens=False)` where each
    element is `[[student_tok_id, logprob], ...]`. Returns None if the reply does not align cleanly
    with the student tokenizer (so CE-only fallback is used without ever corrupting KD alignment).
    """
    if not reply or not lp_content:
        return None
    # Strip trailing whitespace/EOS tokens from lp_content that aren't part of `reply`.
    target_ids = tokenizer.encode(reply, add_special_tokens=False)
    if not target_ids:
        return None

    # Walk lp_content tokens and match them greedily to target_ids.
    chosen_ids: list[int] = []
    kd_topk: list[list[list[float]]] = []
    vocab_size = len(tokenizer)

    for entry in lp_content:
        tok_str = str(entry.get("token", ""))
        if not tok_str:
            continue
        enc = tokenizer.encode(tok_str, add_special_tokens=False)
        if not enc:
            continue
        if len(chosen_ids) >= len(target_ids):
            break
        if len(enc) != 1 or enc[0] != target_ids[len(chosen_ids)]:
            # Leading whitespace or token split mismatch: stop if we haven't started matching whitespace.
            if not chosen_ids and tok_str.isspace():
                continue
            return None
        chosen_ids.append(enc[0])
        alts = entry.get("top_logprobs") or []
        mapped: dict[int, float] = {}
        for alt in alts[:max_k]:
            a_str = str(alt.get("token", ""))
            a_lp = float(alt.get("logprob", -20.0))
            if not a_str or not math.isfinite(a_lp):
                continue
            a_enc = tokenizer.encode(a_str, add_special_tokens=False)
            if len(a_enc) == 1 and 0 <= a_enc[0] < vocab_size:
                tid = int(a_enc[0])
                if tid not in mapped or a_lp > mapped[tid]:
                    mapped[tid] = round(a_lp, 4)
        # Ensure chosen token is always represented
        c_lp = float(entry.get("logprob", 0.0))
        if enc[0] not in mapped and math.isfinite(c_lp):
            mapped[int(enc[0])] = round(c_lp, 4)
        kd_topk.append([[tid, lp] for tid, lp in sorted(mapped.items(), key=lambda kv: -kv[1])[:max_k]])

    if chosen_ids != target_ids:
        return None
    return kd_topk


def cascade_agreement_ok(
    p1: tuple[float, float] | None,
    p2: tuple[float, float] | None,
    p3: tuple[float, float] | None,
    w: int,
    h: int,
    agree_thresh: float = 0.025,
) -> tuple[bool, tuple[float, float] | None]:
    """Check 3-stage GroundCascade agreement for high-precision pseudo-labeling.

    Requires at least Stage 1 & Stage 2 to both parse, and either Stage 1/2 agree within `agree_thresh`
    (when Stage 3 was not needed) or Stage 2/3 agree within `agree_thresh`.
    """
    if p1 is None or p2 is None:
        return False, None
    if p3 is not None:
        return BI.norm_distance(p2, p3, w, h) <= agree_thresh, p3
    return BI.norm_distance(p1, p2, w, h) <= agree_thresh, p2


# --------------------------------------------------------------------------- subcommand: prepare
def cmd_prepare(a: argparse.Namespace) -> int:
    for p in (a.groundcua_it, a.groundcua, a.gnome_vm, a.osatlas, a.pilot_jsonl):
        if p is not None and (is_eval_path(p) or (p.is_dir() and (p / ".EVAL_ONLY").exists())):
            raise SystemExit(f"refusing to read evaluation data: {p}")

    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    refs, eval_texts = load_all_eval_refs(a.eval_dir)
    # Also include Obuntu internal EVAL_SOURCES text/image hashes if present
    extra_eval_dirs = [p for p in (
        pathlib.Path("/root/obuntu-models/data/grounding/cap-20261215-223635"),
        pathlib.Path.home() / "obuntu-models/gym/trajectories/eval.jsonl",
        pathlib.Path("/root/obuntu-models/s2-evalsets"),
        pathlib.Path("/root/obuntu-models/grounding-eval"),
    ) if p.exists()]
    dc = Decontaminator(extra_eval_dirs)
    eval_texts |= dc.texts

    print(f"[prepare] hashing {len(refs)} eval images across all 5 suites...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        ref_h = [h for h in ex.map(GI._hash_ref, refs, chunksize=16) if h is not None]
    if len(ref_h) < 0.95 * len(refs):
        raise SystemExit(f"only {len(ref_h)}/{len(refs)} eval images hashed")
    ref_m = np.stack(ref_h)
    img_cache = ImageDecontamCache(ref_m, max_hamming=a.max_hamming, workers=a.workers)

    stats: dict[str, Any] = {
        "eval_images": len(refs),
        "eval_texts": len(eval_texts),
        "max_hamming": a.max_hamming,
        "held_out_apps": list(HELD_OUT_APPS),
        "seed": a.seed,
    }
    labeled: list[dict[str, Any]] = []
    used_groundcua_screens: set[str] = set()
    dropped: collections.Counter[str] = collections.Counter()

    # 1. GroundCUA-IT train rows (fresh, richer sample than 6k, strictly non-held-out)
    if a.groundcua_it and a.groundcua and a.n_groundcua_it > 0:
        gc_jobs: list[tuple[dict[str, Any], str, str, str]] = []
        for kind, (fname, share) in DISTILL_IT_SOURCES.items():
            jp = a.groundcua_it / fname
            if not jp.is_file():
                continue
            raw_rows = [
                r for r in json.loads(jp.read_text(encoding="utf-8"))
                if r.get("instruction") and 8 <= len(r["instruction"]) <= 360 and not is_held_out_app(r.get("platform"))
            ]
            for r in GI.pick(raw_rows, round(a.n_groundcua_it * share), used_groundcua_screens, rng):
                img = str(a.groundcua / "images" / r["platform"] / f"{r['id']}.png")
                ann = str(a.groundcua / "data" / r["platform"] / f"{r['id']}.json")
                gc_jobs.append((r, kind, img, ann))
            del raw_rows
        img_cache.check_many([j[2] for j in gc_jobs])
        gc_kept = 0
        for r, kind, img, ann in gc_jobs:
            clean, sz = img_cache.status(img)
            if not clean or sz is None:
                dropped["groundcua_near_eval_or_missing"] += 1
                continue
            instr = " ".join(r["instruction"].split())
            if norm_text(instr) in eval_texts:
                dropped["groundcua_eval_text"] += 1
                continue
            w, h = sz
            box = r.get("bbox")
            if not box:
                try:
                    box = GI.box_at(r["cordinate"], json.loads(pathlib.Path(ann).read_text(encoding="utf-8")))
                except (OSError, ValueError, KeyError):
                    box = None
            nb = GI.norm_box(box, w, h) if box else None
            if nb is None:
                dropped["groundcua_bad_box"] += 1
                continue
            view = None
            if rng.random() < a.crop_frac:
                cv = GI.crop_view(nb, w, h, rng.choice(GI.CROP_WIDTHS), rng)
                if cv:
                    view, nb = cv
            nb = [round(v, 5) for v in nb]
            labeled.append({
                "id": row_id("gcit", img, view, instr),
                "image": img,
                "view": view,
                "instruction": instr,
                "bbox": nb,
                "kind": kind,
                "app": r["platform"],
                "src": f"groundcua-it/{kind}",
            })
            gc_kept += 1
        stats["groundcua_it"] = gc_kept

    # 2. GNOME VM rows (Ubuntu GNOME desktop: Calc, VSCode, Writer, Settings, Files, Chrome, etc.)
    if a.gnome_vm and a.gnome_vm.is_file():
        gvm_raw = [json.loads(l) for l in a.gnome_vm.read_text(encoding="utf-8").splitlines() if l.strip()]
        img_cache.check_many([r["image"] for r in gvm_raw])
        gvm_kept = 0
        gvm_extra_crops = 0
        for r in gvm_raw:
            if is_held_out_app(r.get("app")):
                dropped["gnome_vm_held_out"] += 1
                continue
            clean, sz = img_cache.status(r["image"])
            if not clean or sz is None:
                dropped["gnome_vm_near_eval"] += 1
                continue
            instr = " ".join(str(r["instruction"]).split())
            if norm_text(instr) in eval_texts:
                dropped["gnome_vm_eval_text"] += 1
                continue
            labeled.append({
                "id": row_id("gvm", r["image"], r.get("view"), instr),
                "image": r["image"],
                "view": r.get("view"),
                "instruction": instr,
                "bbox": [round(float(v), 5) for v in r["bbox"]],
                "kind": r.get("kind", "atspi"),
                "app": r.get("app", "gnome"),
                "src": f"gnome-vm/{r.get('app', 'gnome')}",
            })
            gvm_kept += 1
            # Add a zoomed cascade crop twin for full-screen GNOME VM rows so 2B masters Stage-2/3 on GNOME!
            if r.get("view") is None and a.gnome_extra_crops and sz[0] >= 1280:
                cv = GI.crop_view(r["bbox"], sz[0], sz[1], rng.choice(GI.CROP_WIDTHS), rng)
                if cv:
                    c_view, c_box = cv
                    labeled.append({
                        "id": row_id("gvmc", r["image"], c_view, instr),
                        "image": r["image"],
                        "view": c_view,
                        "instruction": instr,
                        "bbox": [round(v, 5) for v in c_box],
                        "kind": r.get("kind", "atspi") + "-crop",
                        "app": r.get("app", "gnome"),
                        "src": f"gnome-vm-crop/{r.get('app', 'gnome')}",
                    })
                    gvm_extra_crops += 1
        stats["gnome_vm"] = gvm_kept
        stats["gnome_vm_extra_crops"] = gvm_extra_crops

    # 3. OS-Atlas Linux rows (strictly dhash-decontaminated + optional cascade crops)
    if a.osatlas and a.osatlas.is_file() and a.n_osatlas > 0:
        os_raw = [json.loads(l) for l in a.osatlas.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(os_raw)
        os_cand = os_raw[: min(len(os_raw), int(a.n_osatlas * 1.4))]
        img_cache.check_many([r["image"] for r in os_cand])
        os_kept = 0
        for r in os_cand:
            if os_kept >= a.n_osatlas:
                break
            clean, sz = img_cache.status(r["image"])
            if not clean or sz is None:
                dropped["osatlas_near_eval"] += 1
                continue
            instr = " ".join(str(r.get("instruction") or "").split())
            if not instr or norm_text(instr) in eval_texts:
                dropped["osatlas_eval_text"] += 1
                continue
            tgt = r.get("target") or {}
            nb = GI.norm_box(tgt.get("bbox"), sz[0], sz[1]) if tgt.get("bbox") else None
            if nb is None:
                dropped["osatlas_bad_box"] += 1
                continue
            view = None
            if max(sz) >= 1280 and rng.random() < 0.30:
                cv = GI.crop_view(nb, sz[0], sz[1], rng.choice(GI.CROP_WIDTHS), rng)
                if cv:
                    view, nb = cv
            labeled.append({
                "id": row_id("osa", r["image"], view, instr),
                "image": r["image"],
                "view": view,
                "instruction": instr,
                "bbox": [round(v, 5) for v in nb],
                "kind": "osatlas",
                "app": r.get("app", "linux"),
                "src": "osatlas/linux",
            })
            os_kept += 1
        stats["osatlas"] = os_kept

    # 4. Synthetic spatial-relation pairs on non-held-out GroundCUA screens (dhash-decontaminated)
    if a.groundcua and a.n_synth_spatial > 0:
        if pathlib.Path("/usr/local/lib/obuntu").is_dir() and "/usr/local/lib/obuntu" not in sys.path:
            sys.path.append("/usr/local/lib/obuntu")
        import grounding_public as gp
        import synth_spatial_crops as ssc
        role_map = {"Button": "button", "Input Elements": "text field", "Menu": "menu item",
                    "Navigation": "navigation", "Sidebar": "sidebar item", "Information Display": "label",
                    "Visual Elements": "image", "Others": "element", "": "element"}
        by_app: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
        for jf in sorted((a.groundcua / "data").glob("*/*.json")):
            if not is_held_out_app(jf.parent.name):
                by_app[jf.parent.name].append(jf)
        chosen_jfs: list[tuple[str, pathlib.Path]] = []
        for app, jfs in sorted(by_app.items()):
            rng.shuffle(jfs)
            for jf in jfs[:8]:
                chosen_jfs.append((app, jf))
        rng.shuffle(chosen_jfs)
        sp_kept = 0
        for app, jf in chosen_jfs:
            if sp_kept >= a.n_synth_spatial:
                break
            try:
                ann = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not ann:
                continue
            img_p = str(a.groundcua / "images" / ann[0]["image_path"])
            clean, sz = img_cache.status(img_p)
            if not clean or sz is None:
                dropped["synth_spatial_near_eval"] += 1
                continue
            w, h = sz
            els = []
            for item in ann:
                nm = gp.clean_name(item.get("text", ""))
                if item.get("bbox") and len(item["bbox"]) == 4 and gp.usable(nm, item["bbox"], w, h):
                    els.append({"name": nm, "role": role_map.get(item.get("category") or "", "element"),
                                "bbox": [round(v) for v in item["bbox"]]})
            pairs = ssc.find_spatial_pairs(els, max_pairs=4)
            rng.shuffle(pairs)
            for p in pairs:
                if sp_kept >= a.n_synth_spatial:
                    break
                instr = p["instruction"]
                if norm_text(instr) in eval_texts:
                    continue
                nb = GI.norm_box(p["target"]["bbox"], w, h)
                if nb is None:
                    continue
                view = None
                if rng.random() < 0.30:
                    cv = GI.crop_view(nb, w, h, 1024, rng)
                    if cv:
                        view, nb = cv
                labeled.append({
                    "id": row_id("synsp", img_p, view, instr),
                    "image": img_p,
                    "view": view,
                    "instruction": instr,
                    "bbox": [round(v, 5) for v in nb],
                    "kind": "synth-spatial",
                    "app": app,
                    "src": f"synth-spatial/{app}",
                })
                sp_kept += 1
        stats["synth_spatial"] = sp_kept

    # 5. Unlabeled hard desktop pool (disjoint GroundCUA screens for 4B 3-stage GroundCascade pseudo-labeling)
    unlabeled: list[dict[str, Any]] = []
    if a.groundcua_it and a.groundcua and a.n_unlabeled > 0:
        un_jobs: list[tuple[dict[str, Any], str, str]] = []
        for kind, fname, frac in (
            ("functional", "functional_instructions.json", 0.45),
            ("spatial", "spatial_data.json", 0.30),
            ("icon", "direct_icon_instructions.json", 0.15),
            ("description", "direct_description_instructions.json", 0.10),
        ):
            jp = a.groundcua_it / fname
            if not jp.is_file():
                continue
            raw_rows = [
                r for r in json.loads(jp.read_text(encoding="utf-8"))
                if r.get("instruction") and 8 <= len(r["instruction"]) <= 360
                and not is_held_out_app(r.get("platform"))
                and r["id"] not in used_groundcua_screens
            ]
            for r in GI.pick(raw_rows, round(a.n_unlabeled * frac), used_groundcua_screens, rng):
                img = str(a.groundcua / "images" / r["platform"] / f"{r['id']}.png")
                un_jobs.append((r, kind, img))
            del raw_rows
        img_cache.check_many([j[2] for j in un_jobs])
        for r, kind, img in un_jobs:
            clean, sz = img_cache.status(img)
            if not clean or sz is None:
                dropped["unlabeled_near_eval"] += 1
                continue
            instr = " ".join(r["instruction"].split())
            if norm_text(instr) in eval_texts:
                dropped["unlabeled_eval_text"] += 1
                continue
            unlabeled.append({
                "id": row_id("unlab", img, None, instr),
                "image": img,
                "view": None,
                "instruction": instr,
                "bbox": None,
                "kind": f"unlabeled-{kind}",
                "app": r["platform"],
                "src": f"pseudo-cand/{kind}",
            })
        stats["unlabeled_pool"] = len(unlabeled)

    # 6. Clean Pilot JSON rows (elements, pixels, gym, synth) strictly re-decontaminated
    pilot_clean: list[dict[str, Any]] = []
    if a.pilot_jsonl and a.pilot_jsonl.is_file():
        p_raw = [json.loads(l) for l in a.pilot_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        img_cache.check_many([r["image"] for r in p_raw if r.get("image")])
        for r in p_raw:
            if r.get("mode") == "native":
                continue  # native rows come from our fresh dhash-clean pools above
            src_app = str(r.get("src", "")).split("/", 1)[-1]
            if is_held_out_app(src_app):
                dropped["pilot_held_out"] += 1
                continue
            if r.get("image"):
                clean, _ = img_cache.status(r["image"])
                if not clean:
                    dropped["pilot_near_eval"] += 1
                    continue
            if norm_text(str(r.get("text") or r.get("user") or "")) in eval_texts:
                dropped["pilot_eval_text"] += 1
                continue
            if dc.why_drop({"instruction": r.get("text", ""), "image": r.get("image")}, pathlib.Path(".")):
                dropped["pilot_decontam"] += 1
                continue
            pilot_clean.append(r)
        stats["pilot_clean"] = len(pilot_clean)

    rng.shuffle(labeled)
    rng.shuffle(unlabeled)
    rng.shuffle(pilot_clean)

    (a.out / "labeled_pool.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labeled), encoding="utf-8"
    )
    (a.out / "unlabeled_pool.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in unlabeled), encoding="utf-8"
    )
    (a.out / "pilot_clean.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot_clean), encoding="utf-8"
    )
    stats["labeled_total"] = len(labeled)
    stats["labeled_crops"] = sum(1 for r in labeled if r.get("view") is not None)
    stats["dropped"] = dict(dropped)
    (a.out / "prepare_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


# --------------------------------------------------------------------------- subcommand: mine
def _load_done_ids(path: pathlib.Path) -> set[str]:
    if not path.is_file():
        return set()
    done: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["id"])
        except (ValueError, KeyError):
            continue
    return done


def cmd_mine(a: argparse.Namespace) -> int:
    guard_paths([a.input])
    rows = [json.loads(l) for l in a.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit > 0:
        rows = rows[: a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_ids(a.out)
    t0 = time.monotonic()

    if a.mode == "student":
        fresh = hits = scored = 0
        with a.out.open("a", encoding="utf-8") as fh:
            for r in rows:
                if a.budget_min > 0 and (time.monotonic() - t0) / 60 >= a.budget_min:
                    break
                if r["id"] in done:
                    continue
                b64, w, h = encode_image_b64(r["image"], r.get("view"), max_edge=a.max_edge, image_format=a.image_format)
                rep, _, conf = query_server_logprobs(
                    a.server, b64, r["instruction"], top_logprobs=1, max_tokens=24, image_format=a.image_format
                )
                pt = BI.parse_point_1000(rep, w, h)
                pt_norm = [round(pt[0] / max(1, w), 5), round(pt[1] / max(1, h), 5)] if pt else None
                hit = None
                if r.get("bbox") is not None:
                    b = r["bbox"]
                    hit = bool(pt_norm is not None and b[0] <= pt_norm[0] <= b[2] and b[1] <= pt_norm[1] <= b[3])
                    hits += int(hit)
                    scored += 1
                rec = {"id": r["id"], "student_reply": rep, "student_pt": pt_norm,
                       "student_hit": hit, "student_conf": round(conf, 4)}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.add(r["id"])
                fresh += 1
                if fresh % 100 == 0:
                    el = time.monotonic() - t0
                    acc = f" acc={100*hits/max(1,scored):.1f}%" if scored else ""
                    print(f"[mine:student] done={len(done)}/{len(rows)}{acc} ({fresh/max(0.1,el):.2f} row/s)", flush=True)
        print(json.dumps({"mode": "student", "fresh": fresh, "total_done": len(done),
                          "minutes": round((time.monotonic() - t0) / 60, 1)}), flush=True)
        return 0

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer)

    student_map: dict[str, dict[str, Any]] = {}
    if a.student_scores and a.student_scores.is_file():
        for line in a.student_scores.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sr = json.loads(line)
                student_map[sr["id"]] = sr

    if a.mode == "teacher-kd":
        # Prioritize hard rows where Student 2B missed or had low confidence, then include student hits.
        def priority(r: dict[str, Any]) -> tuple[int, float]:
            sr = student_map.get(r["id"])
            if not sr:
                return (1, 0.5)
            if sr.get("student_hit") is False:
                return (0, float(sr.get("student_conf", 0.0)))
            return (2, float(sr.get("student_conf", 1.0)))

        ordered = sorted(rows, key=priority)
        fresh = t_hits = kd_ok = 0
        with a.out.open("a", encoding="utf-8") as fh:
            for r in ordered:
                if a.budget_min > 0 and (time.monotonic() - t0) / 60 >= a.budget_min:
                    break
                if r["id"] in done:
                    continue
                if a.max_rows > 0 and len(done) >= a.max_rows:
                    break
                b64, w, h = encode_image_b64(r["image"], r.get("view"), max_edge=a.max_edge, image_format=a.image_format)
                rep, lp_content, conf = query_server_logprobs(
                    a.server, b64, r["instruction"], top_logprobs=a.top_logprobs, max_tokens=24,
                    image_format=a.image_format,
                )
                pt = BI.parse_point_1000(rep, w, h)
                pt_norm = [round(pt[0] / max(1, w), 5), round(pt[1] / max(1, h), 5)] if pt else None
                b = r["bbox"]
                hit = bool(pt_norm is not None and b[0] <= pt_norm[0] <= b[2] and b[1] <= pt_norm[1] <= b[3])
                kd_topk = None
                if hit:
                    t_hits += 1
                    kd_topk = map_logprobs_to_student_ids(rep, lp_content, tokenizer, max_k=a.top_logprobs)
                    if kd_topk:
                        kd_ok += 1
                sr = student_map.get(r["id"], {})
                rec = {
                    "id": r["id"],
                    "teacher_reply": rep,
                    "teacher_pt": pt_norm,
                    "teacher_hit": hit,
                    "teacher_conf": round(conf, 4),
                    "student_hit": sr.get("student_hit"),
                    "student_conf": sr.get("student_conf"),
                    "kd_topk": kd_topk,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.add(r["id"])
                fresh += 1
                if fresh % 100 == 0:
                    el = time.monotonic() - t0
                    print(f"[mine:teacher-kd] done={len(done)}/{len(ordered)} t_hit={100*t_hits/fresh:.1f}% "
                          f"kd_ok={100*kd_ok/max(1,t_hits):.1f}% ({fresh/max(0.1,el):.2f} row/s)", flush=True)
        print(json.dumps({"mode": "teacher-kd", "fresh": fresh, "t_hits": t_hits, "kd_ok": kd_ok,
                          "total_done": len(done), "minutes": round((time.monotonic() - t0) / 60, 1)}), flush=True)
        return 0

    if a.mode == "teacher-pseudo":
        # 3-stage GroundCascade agreement-filtered pseudo-labeling on unlabeled hard screens
        fresh = accepted = 0
        with a.out.open("a", encoding="utf-8") as fh:
            for r in rows:
                if a.budget_min > 0 and (time.monotonic() - t0) / 60 >= a.budget_min:
                    break
                if r["id"] in done:
                    continue
                if a.max_rows > 0 and accepted >= a.max_rows:
                    break
                with Image.open(r["image"]) as src:
                    im = src.convert("RGB")
                w, h = im.size
                instr = r["instruction"]
                # Stage 1: full screen
                b64_1, _, _ = encode_image_b64(r["image"], None, max_edge=a.max_edge, image_format=a.image_format)
                rep1, lp1, conf1 = query_server_logprobs(
                    a.server, b64_1, instr, top_logprobs=a.top_logprobs, max_tokens=24, image_format=a.image_format
                )
                p1 = BI.parse_point_1000(rep1, w, h)
                p2 = p3 = None
                last_box = None
                last_rep, last_lp, last_conf = rep1, lp1, conf1
                if p1 is not None and max(w, h) >= int(1024 * 1.4):
                    cx0, cy0, cx1, cy1 = BI.crop_box_around(p1, w, h, 1024, int(1024 * 0.65))
                    b64_2, _, _ = encode_image_b64(r["image"], [cx0, cy0, cx1, cy1], max_edge=a.max_edge,
                                                   image_format=a.image_format)
                    rep2, lp2, conf2 = query_server_logprobs(
                        a.server, b64_2, instr, top_logprobs=a.top_logprobs, max_tokens=24, image_format=a.image_format
                    )
                    pt2 = BI.parse_point_1000(rep2, cx1 - cx0, cy1 - cy0)
                    if pt2 is not None:
                        p2 = (cx0 + pt2[0], cy0 + pt2[1])
                        last_box = [cx0, cy0, cx1, cy1]
                        last_rep, last_lp, last_conf = rep2, lp2, conf2
                        if BI.needs_tight_refinement(p1, p2, (cx0, cy0, cx1, cy1), w, h, agree_thresh=0.03):
                            tx0, ty0, tx1, ty1 = BI.crop_box_around(p2, w, h, 512, int(512 * 0.65))
                            b64_3, _, _ = encode_image_b64(r["image"], [tx0, ty0, tx1, ty1], max_edge=a.max_edge,
                                                           image_format=a.image_format)
                            rep3, lp3, conf3 = query_server_logprobs(
                                a.server, b64_3, instr, top_logprobs=a.top_logprobs, max_tokens=24,
                                image_format=a.image_format,
                            )
                            pt3 = BI.parse_point_1000(rep3, tx1 - tx0, ty1 - ty0)
                            if pt3 is not None:
                                p3 = (tx0 + pt3[0], ty0 + pt3[1])
                                last_box = [tx0, ty0, tx1, ty1]
                                last_rep, last_lp, last_conf = rep3, lp3, conf3
                ok, p_final = cascade_agreement_ok(p1, p2, p3, w, h, agree_thresh=a.agree_thresh)
                # Require high teacher confidence AND disagreement with Student 2B (when student scores provided)
                sr = student_map.get(r["id"])
                disagrees = True
                if ok and p_final is not None and sr and sr.get("student_pt"):
                    sp = (sr["student_pt"][0] * w, sr["student_pt"][1] * h)
                    disagrees = BI.norm_distance(sp, p_final, w, h) > a.min_student_dist
                keep = bool(ok and p_final is not None and last_conf >= a.min_conf and disagrees)
                kd_crop = map_logprobs_to_student_ids(last_rep, last_lp, tokenizer, max_k=a.top_logprobs) if keep else None
                kd_full = (map_logprobs_to_student_ids(rep1, lp1, tokenizer, max_k=a.top_logprobs)
                           if (keep and p1 is not None and BI.norm_distance(p1, p_final, w, h) <= a.agree_thresh) else None)
                rec = {
                    "id": r["id"],
                    "image": r["image"],
                    "instruction": instr,
                    "app": r.get("app"),
                    "kind": r.get("kind"),
                    "accepted": keep,
                    "full_pt": [round(p_final[0] / w, 5), round(p_final[1] / h, 5)] if p_final else None,
                    "full_reply": f"({round(p_final[0] / w * 1000)}, {round(p_final[1] / h * 1000)})" if p_final else None,
                    "crop_view": last_box,
                    "crop_reply": last_rep if keep else None,
                    "teacher_conf": round(last_conf, 4),
                    "kd_full": kd_full,
                    "kd_crop": kd_crop,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.add(r["id"])
                fresh += 1
                accepted += int(keep)
                if fresh % 50 == 0:
                    el = time.monotonic() - t0
                    print(f"[mine:teacher-pseudo] done={len(done)}/{len(rows)} accepted={accepted}/{fresh} "
                          f"({fresh/max(0.1,el):.2f} row/s)", flush=True)
        print(json.dumps({"mode": "teacher-pseudo", "fresh": fresh, "accepted": accepted,
                          "total_done": len(done), "minutes": round((time.monotonic() - t0) / 60, 1)}), flush=True)
        return 0

    raise SystemExit(f"unknown mode: {a.mode}")


# --------------------------------------------------------------------------- subcommand: mix
def cmd_mix(a: argparse.Namespace) -> int:
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    guard_paths([p for p in (a.labeled, a.teacher_kd, a.teacher_pseudo, a.pilot_clean) if p])

    labeled_rows = [json.loads(l) for l in a.labeled.read_text(encoding="utf-8").splitlines() if l.strip()]
    kd_map: dict[str, dict[str, Any]] = {}
    if a.teacher_kd and a.teacher_kd.is_file():
        for l in a.teacher_kd.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                kd_map[r["id"]] = r

    train_rows: list[dict[str, Any]] = []
    grpo_pool: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()

    # 1. Labeled rows (with Teacher 4B verified KD logits when Teacher hit gt_bbox!)
    priority_rows: list[dict[str, Any]] = []
    gt_extra_rows: list[dict[str, Any]] = []
    for r in labeled_rows:
        if is_held_out_app(r.get("app")):
            raise SystemExit(f"HELD_OUT_APPS leak detected in labeled pool: {r.get('app')}")
        kd = kd_map.get(r["id"])
        # Always add eligible labeled rows to GRPO pool (groundcua-it + gnome-vm)
        if str(r.get("src", "")).startswith(("groundcua-it/", "gnome-vm")):
            grpo_pool.append({
                "image": r["image"], "instruction": r["instruction"],
                "bbox": r["bbox"], "view": r.get("view"),
                "kind": r.get("kind", ""), "app": r.get("app", ""),
            })
        if kd and kd.get("teacher_hit") and kd.get("teacher_reply"):
            # Verified teacher coordinate inside gt_bbox + exact autoregressive top-k logprobs!
            row = {
                "mode": "native",
                "image": r["image"],
                "view": r.get("view"),
                "system": None,
                "user": OWL_PROMPT.format(instr=r["instruction"]),
                "answer": kd["teacher_reply"],
                "src": f"kd4b/{r.get('src', 'labeled')}",
                "text": r["instruction"],
            }
            if kd.get("kd_topk"):
                row["kd_topk"] = kd["kd_topk"]
                counts["labeled_with_kd"] += 1
            else:
                counts["labeled_teacher_no_kd"] += 1
            priority_rows.append(row)
            # Upweight golden 4B->2B rows (4B hit, 2B missed) by repeating once if requested
            if a.golden_repeat > 1 and kd.get("student_hit") is False:
                for _ in range(a.golden_repeat - 1):
                    priority_rows.append(dict(row))
                    counts["golden_4b_win_extra"] += 1
        else:
            cx, cy = bbox_center_1000(r["bbox"])
            row = {
                "mode": "native",
                "image": r["image"],
                "view": r.get("view"),
                "system": None,
                "user": OWL_PROMPT.format(instr=r["instruction"]),
                "answer": f"({cx}, {cy})",
                "src": f"gt/{r.get('src', 'labeled')}",
                "text": r["instruction"],
            }
            # Keep all GNOME VM rows in priority (closest to OSWorld-G desktop distribution)
            if str(r.get("src", "")).startswith("gnome-vm"):
                priority_rows.append(row)
                counts["labeled_gt_gnome"] += 1
            else:
                gt_extra_rows.append(row)
                counts["labeled_gt_pool"] += 1

    # 2. Agreement-filtered 4B 3-stage GroundCascade pseudo-labels
    if a.teacher_pseudo and a.teacher_pseudo.is_file():
        for l in a.teacher_pseudo.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if not r.get("accepted"):
                continue
            if is_held_out_app(r.get("app")):
                raise SystemExit(f"HELD_OUT_APPS leak in pseudo pool: {r.get('app')}")
            if r.get("full_reply"):
                row_f: dict[str, Any] = {
                    "mode": "native", "image": r["image"], "view": None, "system": None,
                    "user": OWL_PROMPT.format(instr=r["instruction"]), "answer": r["full_reply"],
                    "src": f"pseudo4b-full/{r.get('kind', 'x')}", "text": r["instruction"],
                }
                if r.get("kd_full"):
                    row_f["kd_topk"] = r["kd_full"]
                priority_rows.append(row_f)
                counts["pseudo_full"] += 1
            if r.get("crop_view") and r.get("crop_reply"):
                row_c: dict[str, Any] = {
                    "mode": "native", "image": r["image"], "view": r["crop_view"], "system": None,
                    "user": OWL_PROMPT.format(instr=r["instruction"]), "answer": r["crop_reply"],
                    "src": f"pseudo4b-crop/{r.get('kind', 'x')}", "text": r["instruction"],
                }
                if r.get("kd_crop"):
                    row_c["kd_topk"] = r["kd_crop"]
                priority_rows.append(row_c)
                counts["pseudo_crop"] += 1

    # 3. Clean Pilot JSON rows (elements, pixels, gym, synth) to preserve Pilot 5-suite capabilities
    pilot_selected: list[dict[str, Any]] = []
    if a.pilot_clean and a.pilot_clean.is_file() and a.max_pilot > 0:
        pilot_rows = [json.loads(l) for l in a.pilot_clean.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(pilot_rows)
        for r in pilot_rows[: a.max_pilot]:
            pilot_selected.append(r)
            counts[f"pilot:{r.get('mode', 'other')}"] += 1

    # Assemble final train_rows: keep ALL priority_rows + pilot_selected, fill remaining budget with gt_extra_rows
    rng.shuffle(gt_extra_rows)
    if a.max_train_rows > 0:
        rem = max(0, a.max_train_rows - len(priority_rows) - len(pilot_selected))
        gt_extra_rows = gt_extra_rows[:rem]
    counts["labeled_gt_extra_kept"] = len(gt_extra_rows)
    train_rows = priority_rows + gt_extra_rows + pilot_selected

    guard_paths([r["image"] for r in train_rows if r.get("image")])
    rng.shuffle(train_rows)
    rng.shuffle(grpo_pool)

    train_path = a.out / "train.jsonl"
    train_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    (a.out / "grpo_pool.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in grpo_pool), encoding="utf-8"
    )
    calib_rep = MI.build_calibration([train_path], a.out / "calib.txt", max_rows=3000, seed=a.seed)
    card = {
        "train_rows": len(train_rows),
        "kd_rows": sum(1 for r in train_rows if r.get("kd_topk")),
        "crop_rows": sum(1 for r in train_rows if r.get("view") is not None),
        "grpo_pool_rows": len(grpo_pool),
        "counts": dict(counts),
        "calib": calib_rep,
        "held_out_apps": list(HELD_OUT_APPS),
    }
    (a.out / "mix-card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(card, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="build strictly decontaminated candidate pools (CPU)")
    p.add_argument("--groundcua-it", type=pathlib.Path, default=None)
    p.add_argument("--groundcua", type=pathlib.Path, default=None)
    p.add_argument("--gnome-vm", type=pathlib.Path, default=None)
    p.add_argument("--osatlas", type=pathlib.Path, default=None)
    p.add_argument("--pilot-jsonl", type=pathlib.Path, default=None)
    p.add_argument("--eval-dir", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--n-groundcua-it", type=int, default=8000)
    p.add_argument("--n-osatlas", type=int, default=1500)
    p.add_argument("--n-synth-spatial", type=int, default=1000)
    p.add_argument("--n-unlabeled", type=int, default=1200)
    p.add_argument("--gnome-extra-crops", action="store_true", default=True)
    p.add_argument("--crop-frac", type=float, default=0.40)
    p.add_argument("--max-hamming", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=21)

    m = sub.add_parser("mine", help="score with Student 2B or extract Teacher 4B KD / pseudo-labels (GPU llama-server)")
    m.add_argument("--mode", choices=["student", "teacher-kd", "teacher-pseudo"], required=True)
    m.add_argument("--input", type=pathlib.Path, required=True)
    m.add_argument("--server", required=True)
    m.add_argument("--out", type=pathlib.Path, required=True)
    m.add_argument("--student-scores", type=pathlib.Path, default=None)
    m.add_argument("--tokenizer", default="/root/obuntu-models/base/GUI-Owl-1.5-2B")
    m.add_argument("--top-logprobs", type=int, default=16)
    m.add_argument("--max-edge", type=int, default=1536)
    m.add_argument("--image-format", choices=["PNG", "JPEG"], default="PNG")
    m.add_argument("--agree-thresh", type=float, default=0.025)
    m.add_argument("--min-conf", type=float, default=0.75)
    m.add_argument("--min-student-dist", type=float, default=0.04)
    m.add_argument("--limit", type=int, default=0)
    m.add_argument("--max-rows", type=int, default=0)
    m.add_argument("--budget-min", type=float, default=0.0)

    x = sub.add_parser("mix", help="assemble final SFT+KD train.jsonl, grpo_pool.jsonl, and calib.txt")
    x.add_argument("--labeled", type=pathlib.Path, required=True)
    x.add_argument("--teacher-kd", type=pathlib.Path, default=None)
    x.add_argument("--teacher-pseudo", type=pathlib.Path, default=None)
    x.add_argument("--pilot-clean", type=pathlib.Path, default=None)
    x.add_argument("--out", type=pathlib.Path, required=True)
    x.add_argument("--golden-repeat", type=int, default=2)
    x.add_argument("--max-pilot", type=int, default=2500)
    x.add_argument("--max-train-rows", type=int, default=0,
                   help="optional cap on total train.jsonl rows (keeps all KD, GNOME VM, pseudo & pilot rows first)")
    x.add_argument("--seed", type=int, default=21)

    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return cmd_prepare(a)
    if a.cmd == "mine":
        return cmd_mine(a)
    return cmd_mix(a)


if __name__ == "__main__":
    raise SystemExit(main())
