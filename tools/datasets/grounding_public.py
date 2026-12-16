#!/usr/bin/env python3
"""Turn public, commercially usable GUI-grounding datasets into Obuntu grounding records.

    grounding_public.py groundcua --root <GroundCUA dir> --out <dir> [--per-image 6] [--max-images N]
    grounding_public.py osatlas   --root <OS-Atlas dir>  --out <dir> [--per-image 6] [--max-images N]

Output: <out>/records.jsonl in the same schema as gen_ui_grounding.py
({"id","image","width","height","scene","theme","task":"ground","instruction",
  "target":{"name","role","bbox","point","point_norm"},"source","license","app"}),
image paths absolute (images stay where they were downloaded, nothing is copied).

Sources (licences checked 2026-12-15):
  ServiceNow/GroundCUA            MIT         87 open-source desktop apps, human-annotated boxes
  OS-Copilot/OS-Atlas-data        Apache-2.0  desktop_domain/linux_* (Linux screenshots)
Instructions reuse Obuntu's grounding templates, so public and Obuntu records look alike.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import struct
import sys
from typing import Iterator

TEMPLATES = ("Click {name}", "Click the {name} {role}", "Where is the {name} {role}?", "Find {name}",
             "Point at {name}", "Select {name}")
ROLE_MAP = {"button": "button", "menu": "menu", "menu item": "menu item", "menuitem": "menu item",
            "tab": "tab", "checkbox": "check box", "check box": "check box", "input": "text field",
            "input element": "text field", "textbox": "text field", "text field": "text field",
            "link": "link", "icon": "icon", "dropdown": "combo box", "combo box": "combo box",
            "slider": "slider", "list item": "list item", "toggle": "toggle button", "text": "label",
            "label": "label", "image": "image"}
LICENSES = {"groundcua": "MIT", "osatlas": "Apache-2.0"}


def png_size(path: pathlib.Path) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", head[16:24])
    except OSError:
        return None


def image_size(path: pathlib.Path) -> tuple[int, int] | None:
    s = png_size(path)
    if s:
        return s
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


def clean_name(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip().strip("\"'")
    return t


def usable(name: str, bbox, w: int, h: int) -> bool:
    if not name or len(name) > 60 or len(name) < 2:
        return False
    if not re.search(r"[A-Za-z]", name):
        return False
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4 or x0 < 0 or y0 < 0 or x1 > w + 1 or y1 > h + 1:
        return False
    return bw * bh < 0.25 * w * h          # whole-window boxes teach nothing


def make_record(source: str, app: str, img: pathlib.Path, w: int, h: int, name: str, role: str,
                bbox, rng: random.Random, uid: str) -> dict:
    x0, y0, x1, y1 = (int(round(v)) for v in bbox)
    px, py = (x0 + x1) // 2, (y0 + y1) // 2
    role = ROLE_MAP.get((role or "").strip().lower(), "")
    tpl = rng.choice(TEMPLATES if role else [t for t in TEMPLATES if "{role}" not in t])
    instr = tpl.format(name=name, role=role).replace("  ", " ")
    return {"id": f"{source}-{uid}", "image": str(img), "width": w, "height": h,
            "scene": f"{source}-{hashlib.sha1(str(img).encode()).hexdigest()[:12]}", "theme": app, "task": "ground", "instruction": instr,
            "target": {"name": name, "role": role or "element", "bbox": [x0, y0, x1, y1], "point": [px, py],
                       "point_norm": [round(px / w * 1000), round(py / h * 1000)]},
            "answer": None, "origin": "public", "source": source, "license": LICENSES[source], "app": app}


def pick(elems: list, k: int, rng: random.Random) -> list:
    """Prefer distinct names; never two targets with the same name on one screen (ambiguous)."""
    by = {}
    for e in elems:
        by.setdefault(e[0].lower(), []).append(e)
    unique = [v[0] for v in by.values() if len(v) == 1]
    rng.shuffle(unique)
    return unique[:k]


def groundcua(root: pathlib.Path, per_image: int, max_images: int, rng: random.Random) -> Iterator[dict]:
    files = sorted((root / "data").glob("*/*.json"))
    rng.shuffle(files)
    n = 0
    for jf in files:
        if max_images and n >= max_images:
            break
        try:
            ann = json.loads(jf.read_text())
        except (OSError, ValueError):
            continue
        if not ann:
            continue
        img = root / "images" / ann[0]["image_path"]
        size = image_size(img)
        if not size:
            continue
        w, h = size
        app = jf.parent.name
        elems = [(clean_name(a.get("text", "")), a.get("category") or "", a["bbox"]) for a in ann
                 if a.get("bbox") and len(a["bbox"]) == 4]
        elems = [e for e in elems if usable(e[0], e[2], w, h)]
        chosen = pick(elems, per_image, rng)
        if not chosen:
            continue
        n += 1
        for i, (name, role, bbox) in enumerate(chosen):
            yield make_record("groundcua", app, img, w, h, name, role, bbox, rng, f"{jf.stem[:12]}-{i}")


def osatlas(root: pathlib.Path, per_image: int, max_images: int, rng: random.Random) -> Iterator[dict]:
    """desktop_domain/linux_splited.json: [{"img_filename", "elements":[{"instruction","bbox"}...]}]
    (bbox may be relative 0-1 or pixels; both handled). Images unzipped next to the json."""
    dd = root / "desktop_domain"
    raw = json.loads((dd / "linux_splited.json").read_text())
    merged: dict[str, list] = {}              # the json repeats each screenshot in several parts
    for it in raw:
        merged.setdefault(it.get("img_filename") or it.get("image") or "", []).extend(it.get("elements", []))
    data = [{"img_filename": k, "elements": v} for k, v in merged.items() if k]
    rng.shuffle(data)
    img_dirs = [p for p in dd.rglob("*") if p.is_dir()] + [dd]
    n = 0
    for item in data:
        if max_images and n >= max_images:
            break
        fn = item.get("img_filename") or item.get("image") or ""
        img = next((d / fn for d in img_dirs if (d / fn).exists()), None)
        if img is None:
            img = next((d / pathlib.Path(fn).name for d in img_dirs if (d / pathlib.Path(fn).name).exists()), None)
        if img is None:
            continue
        size = image_size(img)
        if not size:
            continue
        w, h = size
        elems = []
        for e in item.get("elements", []):
            b = e.get("bbox")
            if not b or len(b) != 4:
                continue
            if max(b) <= 1.0:
                b = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            elems.append((clean_name(e.get("instruction", "")), e.get("data_type", "") or "", b))
        elems = [e for e in elems if usable(e[0], e[2], w, h)]
        chosen = pick(elems, per_image, rng)
        if not chosen:
            continue
        n += 1
        uid = hashlib.sha1(fn.encode()).hexdigest()[:12]
        for i, (name, role, bbox) in enumerate(chosen):
            yield make_record("osatlas", "linux", img, w, h, name, role, bbox, rng, f"{uid}-{i}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["groundcua", "osatlas"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-image", type=int, default=6)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = (groundcua if a.source == "groundcua" else osatlas)(pathlib.Path(a.root), a.per_image, a.max_images, rng)
    n, apps = 0, {}
    with open(out / "records.jsonl", "w") as f:
        for r in gen:
            f.write(json.dumps(r) + "\n")
            n += 1
            apps[r["app"]] = apps.get(r["app"], 0) + 1
    (out / "manifest.json").write_text(json.dumps({"source": a.source, "license": LICENSES[a.source],
                                                   "records": n, "apps": apps}, indent=1))
    print(json.dumps({"records": n, "apps": len(apps)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
