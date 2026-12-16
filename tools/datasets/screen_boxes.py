#!/usr/bin/env python3
"""All UI elements per screenshot, for training Obuntu's own screen element detector.

    screen_boxes.py groundcua --root <GroundCUA dir> --out boxes-groundcua.jsonl
    screen_boxes.py osatlas   --root <OS-Atlas dir>  --out boxes-osatlas.jsonl
    screen_boxes.py obuntu    --root <VM capture dir> --out boxes-obuntu.jsonl

One line per screenshot: {"image","width","height","source","license",
                          "boxes":[[x0,y0,x1,y1,cls,"text"], ...]}  (pixels, cls = index in CLASSES)
Unlike grounding_public.py (a few instruction targets per screen), a detector needs EVERY element on
the screen so that unboxed areas really are background. Folders marked EVAL_ONLY are refused.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import decontam  # noqa: E402
from grounding_public import image_size  # noqa: E402

CLASSES = ("button", "text_field", "toggle", "list_item", "tab", "link", "icon", "text", "image", "other")
_MAP = {
    "button": "button", "push button": "button", "toggle button": "toggle", "split button": "button",
    "input": "text_field", "input element": "text_field", "textbox": "text_field", "text field": "text_field",
    "entry": "text_field", "password text": "text_field", "combo box": "text_field", "dropdown": "text_field",
    "spin button": "text_field", "search": "text_field",
    "checkbox": "toggle", "check box": "toggle", "radio button": "toggle", "toggle": "toggle", "switch": "toggle",
    "slider": "toggle",
    "menu": "list_item", "menu item": "list_item", "menuitem": "list_item", "list item": "list_item",
    "table cell": "list_item", "tree item": "list_item", "option": "list_item", "row": "list_item",
    "tab": "tab", "page tab": "tab",
    "link": "link", "hyperlink": "link",
    "icon": "icon",
    "text": "text", "label": "text", "static": "text", "heading": "text", "paragraph": "text", "caption": "text",
    "image": "image", "picture": "image", "canvas": "image", "visual elements": "image",
    "check menu item": "list_item", "radio menu item": "list_item", "sidebar": "list_item",
    "navigation": "tab", "information display": "text", "input elements": "text_field",
}


def cls_of(role: str) -> int:
    key = re.sub(r"[-_]+", " ", (role or "").strip().lower())
    return CLASSES.index(_MAP.get(key, "other"))


def ok_box(b, w: int, h: int) -> list[int] | None:
    x0, y0, x1, y1 = (float(v) for v in b)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3 or (x1 - x0) * (y1 - y0) > 0.4 * w * h:
        return None
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


def text_of(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()[:80]


def groundcua_class(category: str, box: list[int], text: str) -> int:
    """About half of GroundCUA's elements have no category: a labelled one is text, a small square one an icon."""
    if category:
        return cls_of(category)
    bw, bh = box[2] - box[0], box[3] - box[1]
    if text_of(text):
        return CLASSES.index("text")
    if bw <= 48 and bh <= 48 and 0.6 <= bw / max(1, bh) <= 1.6:
        return CLASSES.index("icon")
    return CLASSES.index("other")


def groundcua(root: pathlib.Path):
    for jf in sorted((root / "data").glob("*/*.json")):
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
        boxes = []
        for a in ann:
            b = ok_box(a["bbox"], w, h) if a.get("bbox") and len(a["bbox"]) == 4 else None
            if b:
                boxes.append(b + [groundcua_class(a.get("category") or "", b, a.get("text", "")), text_of(a.get("text", ""))])
        if boxes:
            yield {"image": str(img), "width": w, "height": h, "source": "groundcua", "license": "MIT",
                   "app": jf.parent.name, "boxes": boxes}


def osatlas(root: pathlib.Path):
    dd = root / "desktop_domain"
    merged: dict[str, list] = {}
    for it in json.loads((dd / "linux_splited.json").read_text()):
        merged.setdefault(it.get("img_filename", ""), []).extend(it.get("elements", []))
    for fn, elems in sorted(merged.items()):
        img = dd / "linux_images" / fn
        size = image_size(img) if img.exists() else None
        if not size:
            continue
        w, h = size
        boxes, seen = [], set()
        for e in elems:
            b = e.get("bbox")
            if not b or len(b) != 4:
                continue
            if max(b) <= 1.0:
                b = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            b = ok_box(b, w, h)
            if b and tuple(b) not in seen:
                seen.add(tuple(b))
                boxes.append(b + [cls_of(e.get("data_type", "")), text_of(e.get("instruction", ""))])
        if boxes:
            yield {"image": str(img), "width": w, "height": h, "source": "osatlas", "license": "Apache-2.0",
                   "app": "linux", "boxes": boxes}


def obuntu(root: pathlib.Path):
    """A tools/vm capture dir (records.jsonl): every element the AT-SPI/hyprctl labeller saw per screenshot."""
    decontam.guard_paths([root])
    per: dict[str, dict] = {}
    for line in open(root / "records.jsonl"):
        r = json.loads(line)
        t = r.get("target") or {}
        if not t.get("bbox"):
            continue
        d = per.setdefault(r["image"], {"image": str(root / r["image"]), "width": r["width"], "height": r["height"],
                                        "source": "obuntu-vm", "license": "own", "app": r.get("theme", ""),
                                        "boxes": [], "_seen": set()})
        b = ok_box(t["bbox"], r["width"], r["height"])
        if b and tuple(b) not in d["_seen"]:
            d["_seen"].add(tuple(b))
            d["boxes"].append(b + [cls_of(t.get("role", "")), text_of(t.get("name", ""))])
    for d in per.values():
        d.pop("_seen")
        if d["boxes"]:
            yield d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["groundcua", "osatlas", "obuntu"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gen = {"groundcua": groundcua, "osatlas": osatlas, "obuntu": obuntu}[a.source](pathlib.Path(a.root))
    n = nb = 0
    with open(a.out, "w") as f:
        for r in gen:
            f.write(json.dumps(r) + "\n")
            n += 1
            nb += len(r["boxes"])
    print(json.dumps({"screens": n, "boxes": nb, "classes": CLASSES}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
