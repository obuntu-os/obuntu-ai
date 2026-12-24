#!/usr/bin/env python3
"""Evaluate Obuntu Vision Actor on industry-standard GUI grounding benchmarks (EVAL_ONLY).

Supported benchmarks (strictly read-only; directories must carry an `.EVAL_ONLY` marker):
  - screenspot-v2  : OS-Copilot/ScreenSpot-v2 (Desktop / Web / Mobile, Text & Icon, n=1,272)
  - osworld-g      : MMInstruction/OSWorld-G (Ubuntu Linux OSWorld grounding, n=510)
  - screenspot-pro : likaixin/ScreenSpot-Pro (High-res pro desktop apps, n=1,581)
  - ui-vision      : ServiceNow/ui-vision (Element grounding: basic / functional / spatial)
  - groundcua-dev  : internal, six held-out GroundCUA apps (tools/datasets/groundcua_it.py); use this one for tuning

Supports evaluating either a local HF+LoRA checkpoint on GPU (`--adapter` or base) or a running
OpenAI-compatible `llama-server` GGUF endpoint (`--server http://127.0.0.1:8080/v1`), or Obuntu's own engine
(`--inferd SOCKET`, tools/inferd), which runs the same cascade in process. Every item records its latency (`ms`,
image loading excluded), so two engines can be compared on speed as well as on accuracy.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROMPT_TMPL = (
    "You are a GUI agent. Locate the screen element for this instruction and answer only "
    "with its click point as (x, y) in relative coordinates from 0 to 1000.\n"
    "Instruction: {instr}"
)
VERIFY_PROMPT_TMPL = (
    "Look at the red crosshair in this zoomed desktop screenshot. "
    "Is the center of the red crosshair pointing directly at the UI element for: {instr}\n"
    "Answer ONLY YES or NO."
)
TILE_PROMPT_TMPL = (
    "You are a GUI agent inspecting one zoomed quadrant of a desktop screen. "
    "If the UI element for the instruction below is clearly visible in this quadrant, "
    "answer ONLY with its click point as (x, y) from 0 to 1000. "
    "If the element is NOT in this quadrant, answer ONLY: NONE\n"
    "Instruction: {instr}"
)
PT_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
XY_RE = re.compile(r"['\"]?x['\"]?\s*[:=]\s*(-?\d+(?:\.\d+)?).*?['\"]?y['\"]?\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.S)


def parse_point_1000(text: str, width: int, height: int) -> tuple[float, float] | None:
    """Parse a (x, y) point in 0..1000 normalized space and map it to image pixel coords."""
    m = PT_RE.search(text or "") or XY_RE.search(text or "")
    if not m:
        return None
    x, y = float(m.group(1)), float(m.group(2))
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return x * width, y * height
    return (x / 1000.0) * width, (y / 1000.0) * height


def point_in_bbox(pt: tuple[float, float] | None, bbox: list[float]) -> bool:
    if pt is None or len(bbox) != 4:
        return False
    x, y = pt
    x0, y0, x1, y1 = bbox
    return x0 <= x <= x1 and y0 <= y <= y1


def point_in_polygon(pt: tuple[float, float] | None, poly: list[float]) -> bool:
    """Ray-casting check for flat [x0, y0, x1, y1, ...] polygon coordinates."""
    if pt is None or len(poly) < 6 or len(poly) % 2 != 0:
        return False
    x, y = pt
    pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def hit_target(pt: tuple[float, float] | None, item: dict[str, Any]) -> bool:
    if item.get("refusal"):
        return pt is None
    if item.get("polygon"):
        return point_in_polygon(pt, item["polygon"])
    return point_in_bbox(pt, item["bbox"])


def crop_box_around(pt: tuple[float, float], w: int, h: int, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    """Compute a clamped (x0, y0, x1, y1) native-resolution crop window centered on `pt`."""
    cw = min(w, crop_w)
    ch = min(h, crop_h)
    x0 = int(round(pt[0] - cw / 2.0))
    y0 = int(round(pt[1] - ch / 2.0))
    x0 = max(0, min(w - cw, x0))
    y0 = max(0, min(h - ch, y0))
    return x0, y0, x0 + cw, y0 + ch


def norm_distance(p1: tuple[float, float], p2: tuple[float, float], w: int, h: int) -> float:
    """Normalized Euclidean distance between two image-pixel points."""
    return math.hypot((p2[0] - p1[0]) / max(1, w), (p2[1] - p1[1]) / max(1, h))


def needs_tight_refinement(
    p1: tuple[float, float],
    p2: tuple[float, float],
    crop_box: tuple[int, int, int, int],
    w: int,
    h: int,
    agree_thresh: float = 0.03,
    edge_margin: float = 0.15,
) -> bool:
    """Return True when Stage-2 disagrees with Stage-1 or lands near the Stage-2 crop border."""
    if norm_distance(p1, p2, w, h) > agree_thresh:
        return True
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    rx = (p2[0] - cx0) / cw
    ry = (p2[1] - cy0) / ch
    near_left = rx < edge_margin and cx0 > 0
    near_right = rx > (1.0 - edge_margin) and cx1 < w
    near_top = ry < edge_margin and cy0 > 0
    near_bottom = ry > (1.0 - edge_margin) and cy1 < h
    return near_left or near_right or near_top or near_bottom


def parse_yes_no(text: str) -> bool | None:
    """Parse YES/NO self-verification reply."""
    low = (text or "").strip().lower()
    if not low:
        return None
    head = re.split(r"[\s.,!?:;]+", low)[0]
    if head in ("yes", "y", "true", "correct"):
        return True
    if head in ("no", "n", "false", "incorrect", "none"):
        return False
    if "yes" in low and "no" not in low:
        return True
    if "no" in low and "yes" not in low:
        return False
    return None


def draw_crosshair_crop(
    im: Image.Image,
    pt: tuple[float, float],
    crop_size: int = 448,
) -> Image.Image:
    """Return a native-res crop centered around `pt` with a high-contrast red crosshair."""
    w, h = im.size
    x0, y0, x1, y1 = crop_box_around(pt, w, h, crop_size, crop_size)
    crop = im.crop((x0, y0, x1, y1)).convert("RGB")
    lx = int(round(pt[0] - x0))
    ly = int(round(pt[1] - y0))
    draw = ImageDraw.Draw(crop)
    r = 14
    arm = 24
    # White outer outline for visibility on dark themes, red inner stroke
    for col, width in (((255, 255, 255), 4), ((255, 40, 40), 2)):
        draw.ellipse((lx - r, ly - r, lx + r, ly + r), outline=col, width=width)
        draw.line((lx - arm, ly, lx - 6, ly), fill=col, width=width)
        draw.line((lx + 6, ly, lx + arm, ly), fill=col, width=width)
        draw.line((lx, ly - arm, lx, ly - 6), fill=col, width=width)
        draw.line((lx, ly + 6, lx, ly + arm), fill=col, width=width)
    return crop


def quadrant_tiles(w: int, h: int, overlap: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Compute 2x2 overlapping high-resolution quadrant tiles covering the full screen."""
    ov_x = int(round(w * overlap * 0.5))
    ov_y = int(round(h * overlap * 0.5))
    mx = w // 2
    my = h // 2
    return [
        (0, 0, min(w, mx + ov_x), min(h, my + ov_y)),
        (max(0, mx - ov_x), 0, w, min(h, my + ov_y)),
        (0, max(0, my - ov_y), min(w, mx + ov_x), h),
        (max(0, mx - ov_x), max(0, my - ov_y), w, h),
    ]


def load_screenspot_v2(root: pathlib.Path) -> list[dict[str, Any]]:
    img_root = root / "images" / "screenspotv2_image"
    if not img_root.is_dir():
        img_root = root / "images"
    items: list[dict[str, Any]] = []
    for split in ("desktop", "web", "mobile"):
        jp = root / f"screenspot_{split}_v2.json"
        if not jp.is_file():
            continue
        for r in json.loads(jp.read_text(encoding="utf-8")):
            x, y, w, h = r["bbox"]
            dtype = str(r.get("data_type", "text")).lower()
            items.append({
                "image": img_root / r["img_filename"],
                "instruction": str(r["instruction"]),
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
                "group": f"{split}/{dtype}",
                "split": split,
                "ui_type": dtype,
            })
    return items


def _parse_osworld_g_box(
    btype: str,
    bc: Any,
    mb: Any = None,
) -> tuple[list[float], list[float] | None, bool] | None:
    """Parse an OSWorld-G annotation strictly: polygons stay polygons, never loosened to mimo_bbox."""
    if btype == "refusal":
        return [0.0, 0.0, 0.0, 0.0], None, True
    if btype == "polygon" and bc and len(bc) >= 6:
        return [0.0, 0.0, 0.0, 0.0], [float(v) for v in bc], False
    if bc and len(bc) == 4:
        x, y, w, h = [float(v) for v in bc]
        return [x, y, x + w, y + h], None, False
    if mb and len(mb) == 4:
        return [float(v) for v in mb], None, False
    return None


def load_osworld_g(
    root: pathlib.Path,
    *,
    include_refusal: bool = False,
    official_json: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Load OSWorld-G strictly (polygons use point_in_polygon; optional full 564-item official JSON)."""
    json_path = official_json or (root / "official" / "OSWorld-G.json")
    img_dir = json_path.parent / "images"
    if include_refusal and json_path.is_file() and img_dir.is_dir():
        items: list[dict[str, Any]] = []
        for row in json.loads(json_path.read_text(encoding="utf-8")):
            btype = str(row.get("box_type") or "bbox").lower()
            parsed = _parse_osworld_g_box(btype, row.get("box_coordinates"), row.get("mimo_bbox"))
            if parsed is None:
                continue
            bbox, poly, is_refusal = parsed
            img_p = img_dir / pathlib.Path(str(row["image_path"])).name
            if not img_p.is_file():
                continue
            gtypes = row.get("GUI_types") or ["other"]
            grp = "Refusal" if is_refusal else (str(gtypes[0]) if isinstance(gtypes, list) and gtypes else str(gtypes))
            items.append({
                "image": img_p,
                "instruction": str(row["instruction"]),
                "bbox": bbox,
                "polygon": poly,
                "refusal": is_refusal,
                "split": "refusal" if is_refusal else ("polygon" if poly else "bbox"),
                "group": grp,
            })
        return items

    import pyarrow.parquet as pq
    pf = root / "data" / "test-00000-of-00001.parquet"
    table = pq.read_table(pf)
    items = []
    for idx in range(len(table)):
        row = {c: table[c][idx].as_py() for c in table.column_names}
        btype = str(row.get("box_type") or "bbox").lower()
        if btype == "refusal" and not include_refusal:
            continue
        parsed = _parse_osworld_g_box(btype, row.get("box_coordinates"), row.get("mimo_bbox"))
        if parsed is None:
            continue
        bbox, poly, is_refusal = parsed
        gtypes = row.get("GUI_types") or ["other"]
        grp = "Refusal" if is_refusal else (str(gtypes[0]) if isinstance(gtypes, list) and gtypes else str(gtypes))
        img_obj = row.get("image") or {}
        img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        if not img_bytes:
            continue
        items.append({
            "image_bytes": img_bytes,
            "instruction": str(row["instruction"]),
            "bbox": bbox,
            "polygon": poly,
            "refusal": is_refusal,
            "split": "refusal" if is_refusal else ("polygon" if poly else "bbox"),
            "group": grp,
        })
    return items


def load_screenspot_pro(root: pathlib.Path) -> list[dict[str, Any]]:
    ann_dir = root / "annotations"
    img_root = root / "images"
    items: list[dict[str, Any]] = []
    for jp in sorted(ann_dir.glob("*.json")):
        for r in json.loads(jp.read_text(encoding="utf-8")):
            img_p = img_root / r["img_filename"]
            if not img_p.is_file():
                continue
            grp = str(r.get("group") or "Other")
            utype = str(r.get("ui_type") or "text").lower()
            items.append({
                "image": img_p,
                "instruction": str(r["instruction"]),
                "bbox": [float(v) for v in r["bbox"]],
                "group": f"{grp}/{utype}",
                "category": grp,
                "ui_type": utype,
            })
    return items


def load_ui_vision(root: pathlib.Path, limit_per_split: int = 0) -> list[dict[str, Any]]:
    ann_dir = root / "annotations" / "element_grounding"
    img_root = root / "images"
    items: list[dict[str, Any]] = []
    for split in ("basic", "functional", "spatial"):
        jp = ann_dir / f"element_grounding_{split}.json"
        if not jp.is_file():
            continue
        rows = json.loads(jp.read_text(encoding="utf-8"))
        if limit_per_split > 0:
            step = max(1, len(rows) // limit_per_split)
            rows = rows[::step][:limit_per_split]
        for r in rows:
            img_p = img_root / r["image_path"]
            if not img_p.is_file():
                continue
            items.append({
                "image": img_p,
                "instruction": str(r["prompt_to_evaluate"]),
                "bbox": [float(v) for v in r["bbox"]],
                "group": split,
                "ui_type": str(r.get("element_type") or "other").lower(),
            })
    return items


def load_groundcua_dev(root: pathlib.Path) -> list[dict[str, Any]]:
    """Internal tuning set (six held-out apps) from tools/datasets/groundcua_it.py: DIR/dev.jsonl, boxes in 0..1."""
    items: list[dict[str, Any]] = []
    for line in (root / "dev.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        with Image.open(r["image"]) as im:
            w, h = im.size
        x0, y0, x1, y1 = r["bbox"]
        items.append({"image": r["image"], "instruction": r["instruction"],
                      "bbox": [x0 * w, y0 * h, x1 * w, y1 * h], "group": r["kind"]})
    return items


def open_item_image(item: dict[str, Any]) -> Image.Image:
    if "image_bytes" in item:
        return Image.open(io.BytesIO(item["image_bytes"])).convert("RGB")
    return Image.open(item["image"]).convert("RGB")


class ServerBackend:
    def __init__(self, base_url: str, max_edge: int = 1536, model: str = "obuntu-actor", image_format: str = "PNG",
                 crop_slot: bool = False):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_edge = max_edge
        self.model = model
        self.image_format = image_format
        self.crop_slot = crop_slot  # llama-server --parallel 2: crops use slot 1, so slot 0 keeps the screen's KV

    def predict(self, im: Image.Image, instruction: str, prompt_tmpl: str = PROMPT_TMPL, crop: bool = False) -> str:
        return self.predict_scored(im, instruction, prompt_tmpl, crop)[0]

    def predict_scored(self, im: Image.Image, instruction: str, prompt_tmpl: str = PROMPT_TMPL, crop: bool = False,
                       temperature: float = 0.0, seed: int = 0) -> tuple[str, float]:
        """(reply, confidence): confidence is the lowest probability among the reply's digit tokens (1.0 if none)."""
        work = im.copy()
        work.thumbnail((self.max_edge, self.max_edge))
        buf = io.BytesIO()
        work.save(buf, format=self.image_format, **({"quality": 82} if self.image_format == "JPEG" else {}))
        b64 = base64.b64encode(buf.getvalue()).decode()
        body = json.dumps({
            "model": self.model,
            "temperature": temperature,
            "seed": seed,
            "logprobs": True,
            "top_logprobs": 1,
            "max_tokens": 48,
            **({"id_slot": int(crop)} if self.crop_slot else {}),
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/{self.image_format.lower()};base64,{b64}"}},
                    {"type": "text", "text": prompt_tmpl.format(instr=instruction)},
                ],
            }],
        }).encode()
        data = post_json_retry(self.url, body)
        ch = data["choices"][0]
        return str(ch["message"]["content"] or ""), digit_confidence((ch.get("logprobs") or {}).get("content") or [])


def post_json_retry(url: str, body: bytes, timeout: float = 180, attempts: int = 3, wait_s: float = 10,
                    opener: Any = None) -> dict[str, Any]:
    """POST and parse JSON; a stalled or dropped request is sent again.

    A greedy reply with a fixed seed does not depend on the attempt, so a retry cannot change a score. Without it,
    one stall under memory pressure ended a 4-hour benchmark run (2026-12-23).
    """
    opener = opener or urllib.request.urlopen
    for k in range(attempts):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with opener(req, timeout=timeout) as r:
                return json.loads(r.read())
        except (TimeoutError, ConnectionError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError) or k == attempts - 1:
                raise
            print(f"[server] {type(e).__name__}: retry {k + 1} of {attempts - 1}", file=sys.stderr, flush=True)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def digit_confidence(tokens: list[dict[str, Any]]) -> float:
    """Lowest probability of a token that carries a digit of the coordinates: a hesitant digit is a hesitant click."""
    ps = [math.exp(float(t["logprob"])) for t in tokens if any(c.isdigit() for c in str(t.get("token", "")))]
    return min(ps) if ps else 1.0


def medoid(points: list[tuple[float, float]]) -> tuple[float, float]:
    """The candidate with the smallest summed distance to the others (a vote that keeps a real click point)."""
    return min(points, key=lambda p: sum(math.hypot(p[0] - q[0], p[1] - q[1]) for q in points))


class InferdBackend:
    """Obuntu's own engine: one raw-RGB request per item, the cascade runs inside the engine."""

    def __init__(self, sock_path: str):
        sys.path.insert(0, str(HERE.parents[1] / "inferd"))
        import inferd_client
        self.client = inferd_client
        self.sock_path = sock_path

    def ground(self, im: Image.Image, instruction: str, crop_zoom: int, cascade_tight: int, agree: float) -> dict[str, Any]:
        r = self.client.ground_rgb(im.tobytes(), im.width, im.height, instruction, crop_zoom, cascade_tight,
                                   agree=agree, sock_path=self.sock_path, timeout=180)
        if "error" in r:  # an engine fault must stop the run, not count as a wrong answer
            raise RuntimeError(f"obuntu-inferd: {r['error']}")
        return r


class TorchBackend:
    def __init__(self, base: str, adapter: str | None, max_pixels: int = 1536 * 1024):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(base, max_pixels=max_pixels)
        self.model = AutoModelForImageTextToText.from_pretrained(
            base, dtype=torch.bfloat16, device_map="cuda:0"
        )
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def predict(self, im: Image.Image, instruction: str, prompt_tmpl: str = PROMPT_TMPL) -> str:
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": im},
                {"type": "text", "text": prompt_tmpl.format(instr=instruction)},
            ],
        }]
        txt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[txt], images=[im], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=40, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:]
        return self.proc.decode(gen, skip_special_tokens=True).strip()


def run_suite(
    name: str,
    items: list[dict[str, Any]],
    backend: Any,
    log_every: int = 100,
    crop_zoom: int = 0,
    cascade_tight: int = 0,
    cascade_agree_thresh: float = 0.03,
    verify_crosshair: bool = False,
    tile_scan: bool = False,
    micro: int = 0,
    micro_conf: float = 1.0,
    vote: int = 0,
    vote_conf: float = 0.0,
) -> dict[str, Any]:
    """micro: a fourth, closer crop of this width when the last answer's confidence is below micro_conf.
    vote: when the first answer's confidence is below vote_conf, sample `vote` more answers on the last crop
    (temperature 0.7) and click the medoid of them and the greedy answer."""
    in_engine = hasattr(backend, "ground")
    as_crop = {"crop": True} if isinstance(backend, ServerBackend) else {}
    if in_engine and (verify_crosshair or tile_scan):
        raise ValueError("--verify-crosshair/--tile-scan are not wired up for --inferd")
    t0 = time.monotonic()
    ok = unparsed = stage3_count = tile_count = verify_rescued = micro_count = vote_count = 0
    scored = isinstance(backend, ServerBackend)
    by_group: dict[str, list[int]] = collections.defaultdict(list)
    by_split: dict[str, list[int]] = collections.defaultdict(list)
    records: list[dict[str, Any]] = []  # per item, so two runs can be compared paired (compare_runs.py)
    for i, item in enumerate(items, 1):
        im = open_item_image(item)
        w, h = im.size
        instr = item["instruction"]
        extra: dict[str, Any] = {}
        t_item = time.monotonic()
        if in_engine:
            r = backend.ground(im, instr, crop_zoom, cascade_tight, cascade_agree_thresh)
            pt = (float(r["x"]), float(r["y"])) if r["ok"] else None
            stage3_count += r["stages"] >= 3
            extra = {"engine_ms": round(r["ms"], 1), "resize_ms": round(r["resize_ms"], 2),
                     "recv_ms": round(r["recv_ms"], 2), "calls": r["calls"]}
        else:
            if scored:
                rep1, conf1 = backend.predict_scored(im, instr)
                extra["conf1"] = round(conf1, 4)
            else:
                rep1 = backend.predict(im, instr)
            pt = parse_point_1000(rep1, w, h)
        last_box, last_conf = None, 1.0
        if not in_engine and pt is not None and crop_zoom > 0 and max(w, h) >= int(crop_zoom * 1.4):
            p1 = pt
            cx0, cy0, cx1, cy1 = crop_box_around(p1, w, h, crop_zoom, int(crop_zoom * 0.65))
            crop_im = im.crop((cx0, cy0, cx1, cy1))
            reply2, last_conf = backend.predict_scored(crop_im, instr, crop=True) if scored else (
                backend.predict(crop_im, instr, **as_crop), 1.0)
            pt2 = parse_point_1000(reply2, cx1 - cx0, cy1 - cy0)
            if pt2 is not None:
                p2 = (cx0 + pt2[0], cy0 + pt2[1])
                pt = p2
                last_box = (cx0, cy0, cx1, cy1)
                if cascade_tight > 0 and needs_tight_refinement(
                    p1, p2, (cx0, cy0, cx1, cy1), w, h, agree_thresh=cascade_agree_thresh
                ):
                    stage3_count += 1
                    tx0, ty0, tx1, ty1 = crop_box_around(p2, w, h, cascade_tight, int(cascade_tight * 0.65))
                    tight_im = im.crop((tx0, ty0, tx1, ty1))
                    reply3, conf3 = backend.predict_scored(tight_im, instr, crop=True) if scored else (
                        backend.predict(tight_im, instr, **as_crop), 1.0)
                    pt3 = parse_point_1000(reply3, tx1 - tx0, ty1 - ty0)
                    if pt3 is not None:
                        pt = (tx0 + pt3[0], ty0 + pt3[1])
                        last_box, last_conf = (tx0, ty0, tx1, ty1), conf3
            if scored and micro > 0 and pt is not None and last_conf < micro_conf:
                micro_count += 1
                mx0, my0, mx1, my1 = crop_box_around(pt, w, h, micro, int(micro * 0.65))
                rep4, conf4 = backend.predict_scored(im.crop((mx0, my0, mx1, my1)), instr, crop=True)
                pt4 = parse_point_1000(rep4, mx1 - mx0, my1 - my0)
                if pt4 is not None:
                    pt = (mx0 + pt4[0], my0 + pt4[1])
                    last_box, last_conf = (mx0, my0, mx1, my1), conf4
            if scored and vote > 0 and pt is not None and last_box is not None and extra.get("conf1", 1.0) < vote_conf:
                vote_count += 1
                bx0, by0, bx1, by1 = last_box
                cands = [pt]
                for k in range(vote):
                    rk, _ = backend.predict_scored(im.crop(last_box), instr, crop=True, temperature=0.7, seed=k + 1)
                    pk = parse_point_1000(rk, bx1 - bx0, by1 - by0)
                    if pk is not None:
                        cands.append((bx0 + pk[0], by0 + pk[1]))
                pt = medoid(cands)
            extra["conf_last"] = round(last_conf, 4)

        # GroundCascade v2: Crosshair visual self-verification + adaptive 2x2 high-res tile scan
        if verify_crosshair and tile_scan and pt is not None and max(w, h) >= 1600:
            v_im = draw_crosshair_crop(im, pt, crop_size=448)
            v_reply = backend.predict(v_im, instr, prompt_tmpl=VERIFY_PROMPT_TMPL)
            if parse_yes_no(v_reply) is False:
                tile_count += 1
                best_pt = pt
                for qx0, qy0, qx1, qy1 in quadrant_tiles(w, h, overlap=0.15):
                    q_im = im.crop((qx0, qy0, qx1, qy1))
                    q_reply = backend.predict(q_im, instr, prompt_tmpl=TILE_PROMPT_TMPL)
                    if "none" in (q_reply or "").lower():
                        continue
                    q_pt = parse_point_1000(q_reply, qx1 - qx0, qy1 - qy0)
                    if q_pt is None:
                        continue
                    cand = (qx0 + q_pt[0], qy0 + q_pt[1])
                    # Verify zoomed candidate with crosshair before adopting
                    cv_im = draw_crosshair_crop(im, cand, crop_size=448)
                    cv_reply = backend.predict(cv_im, instr, prompt_tmpl=VERIFY_PROMPT_TMPL)
                    if parse_yes_no(cv_reply) is True:
                        # Refine verified tile hit with tight native-res crop
                        rf_w = cascade_tight if cascade_tight > 0 else 512
                        rx0, ry0, rx1, ry1 = crop_box_around(cand, w, h, rf_w, int(rf_w * 0.65))
                        r_reply = backend.predict(im.crop((rx0, ry0, rx1, ry1)), instr)
                        r_pt = parse_point_1000(r_reply, rx1 - rx0, ry1 - ry0)
                        best_pt = (rx0 + r_pt[0], ry0 + r_pt[1]) if r_pt is not None else cand
                        verify_rescued += 1
                        break
                pt = best_pt

        ms = (time.monotonic() - t_item) * 1e3
        if pt is None and not item.get("refusal"):
            unparsed += 1
        hit = int(hit_target(pt, item))
        ok += hit
        records.append({"i": item.get("index", i - 1), "key": hashlib.sha1(str(instr).encode("utf-8")).hexdigest()[:12], "hit": hit,
                        "pt": None if pt is None else [round(float(pt[0]), 1), round(float(pt[1]), 1)],
                        "ms": round(ms, 1), **extra})
        by_group[item["group"]].append(hit)
        if "split" in item:
            by_split[item["split"]].append(hit)
        elif "category" in item:
            by_split[item["category"]].append(hit)
        if i % log_every == 0 or i == len(items):
            el = time.monotonic() - t0
            print(
                f"[{name}] {i}/{len(items)} acc={100*ok/i:.2f}% unparsed={unparsed} "
                f"s3={stage3_count} tiles={tile_count} rescued={verify_rescued} ({i/max(0.1,el):.2f} img/s)",
                flush=True,
            )
    n = max(1, len(items))
    return {
        "benchmark": name,
        "n": len(items),
        "accuracy": round(ok / n, 4),
        "unparsed": unparsed,
        "crop_zoom": crop_zoom,
        "cascade_tight": cascade_tight,
        "verify_crosshair": verify_crosshair,
        "tile_scan": tile_scan,
        "stage3_triggered": stage3_count,
        "tile_scan_triggered": tile_count,
        "verify_rescued": verify_rescued,
        "micro": micro, "micro_conf": micro_conf, "micro_triggered": micro_count,
        "vote": vote, "vote_conf": vote_conf, "vote_triggered": vote_count,
        "seconds": round(time.monotonic() - t0, 1),
        "by_split": {k: [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_split.items())},
        "by_group": {k: [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_group.items())},
        "items": records,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-dir", type=pathlib.Path, required=True, help="Directory with .EVAL_ONLY marker")
    ap.add_argument("--suites", nargs="+", default=["screenspot-v2", "osworld-g", "screenspot-pro", "ui-vision"],
                    choices=["screenspot-v2", "osworld-g", "screenspot-pro", "ui-vision", "groundcua-dev"])
    ap.add_argument("--base", default="mPLUG/GUI-Owl-1.5-2B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter path (omit for base model eval)")
    ap.add_argument("--server", default=None, help="OpenAI-compatible server base URL instead of PyTorch GPU")
    ap.add_argument("--image-format", default="PNG", choices=["PNG", "BMP", "JPEG"],
                    help="--server: how screens are sent (PNG and BMP are the same pixels; JPEG is what the OS sends, quality 82)")
    ap.add_argument("--max-edge", type=int, default=1536, help="--server: long edge the full screen is reduced to")
    ap.add_argument("--crop-slot", action="store_true", help="--server with --parallel 2: crops do not evict the screen's KV")
    ap.add_argument("--inferd", default=None, metavar="SOCKET", help="obuntu-inferd socket instead of a server")
    ap.add_argument("--max-pixels", type=int, default=1536 * 1024)
    ap.add_argument("--crop-zoom", type=int, default=0,
                    help="Optional 2-stage native-res crop zoom width (e.g. 1024) for high-res screens")
    ap.add_argument("--cascade-tight", type=int, default=0,
                    help="Optional Stage-3 tight native-res crop width (e.g. 512) triggered on Stage-1/2 disagreement")
    ap.add_argument("--cascade-agree-thresh", type=float, default=0.03,
                    help="Normalized distance above which Stage-3 tight refinement triggers")
    ap.add_argument("--verify-crosshair", action="store_true",
                    help="GroundCascade v2: self-verify predicted click point on a 448px red-crosshair crop")
    ap.add_argument("--tile-scan", action="store_true",
                    help="GroundCascade v2: fall back to 2x2 overlapping 4K quadrant search when verification rejects")
    ap.add_argument("--micro", type=int, default=0, help="width of a 4th, closer crop for unsure answers (e.g. 256)")
    ap.add_argument("--micro-conf", type=float, default=1.0, help="run --micro when the last answer's confidence is below")
    ap.add_argument("--vote", type=int, default=0, help="extra sampled answers on the last crop for unsure items")
    ap.add_argument("--vote-conf", type=float, default=0.0, help="vote when the first answer's confidence is below")
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional stratified cap per suite for rapid A/B ablations (0 = full suite)")
    ap.add_argument("--shard", default="0/1", metavar="I/N",
                    help="Run every N-th item starting at I: alternate engines shard by shard on a busy machine")
    ap.add_argument("--ui-vision-limit", type=int, default=300,
                    help="Per-split sample cap for UI-Vision (0 = full 5,479)")
    ap.add_argument("--strict-official", action="store_true",
                    help="Full like-for-like official suites: OSWorld-G 564 (incl. 54 refusals & strict polygons) + full UI-Vision 5,479")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    if a.strict_official:
        a.ui_vision_limit = 0

    if not (a.bench_dir / ".EVAL_ONLY").exists():
        raise SystemExit(f"Refusing to run: {a.bench_dir} is missing .EVAL_ONLY marker")

    if a.inferd:
        backend: Any = InferdBackend(a.inferd)
        label = "inferd"
    elif a.server:
        backend = ServerBackend(a.server, max_edge=a.max_edge, image_format=a.image_format, crop_slot=a.crop_slot)
        label = f"server:{a.server}"
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        backend = TorchBackend(a.base, a.adapter, max_pixels=a.max_pixels)
        label = "obuntu-actor" if a.adapter else f"base:{a.base}"

    a.out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": label, "benchmarks": {}}

    loaders = {
        "screenspot-v2": lambda: load_screenspot_v2(a.bench_dir / "screenspot-v2"),
        "osworld-g": lambda: load_osworld_g(a.bench_dir / "osworld-g", include_refusal=a.strict_official),
        "screenspot-pro": lambda: load_screenspot_pro(a.bench_dir / "screenspot-pro"),
        "ui-vision": lambda: load_ui_vision(a.bench_dir / "ui-vision", limit_per_split=a.ui_vision_limit),
        "groundcua-dev": lambda: load_groundcua_dev(a.bench_dir / "groundcua-dev"),
    }
    for s in a.suites:
        items = loaders[s]()
        if not items:
            print(f"[skip] {s}: 0 items found", flush=True)
            continue
        for n, it in enumerate(items):  # position in the full suite, so subsets and shards stay comparable
            it["index"] = n
        if a.limit > 0 and len(items) > a.limit:
            step = max(1, len(items) // a.limit)
            items = items[::step][: a.limit]
        shard, shards = (int(x) for x in a.shard.split("/"))
        items = items[shard::shards]
        res = run_suite(
            s,
            items,
            backend,
            crop_zoom=a.crop_zoom,
            cascade_tight=a.cascade_tight,
            cascade_agree_thresh=a.cascade_agree_thresh,
            verify_crosshair=a.verify_crosshair,
            tile_scan=a.tile_scan,
            micro=a.micro,
            micro_conf=a.micro_conf,
            vote=a.vote,
            vote_conf=a.vote_conf,
        )
        (a.out / f"{s}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        summary["benchmarks"][s] = {
            "n": res["n"],
            "accuracy": res["accuracy"],
            "unparsed": res["unparsed"],
            "by_split": res["by_split"],
        }

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
