#!/usr/bin/env python3
"""GRPO / SFT grounding rows from the GNOME corpus VM's snapshots (screenshot + AT-SPI elements).

    build_rows.py --snapshots DIR --eval-dir ~/obuntu-models/benchmarks --out DIR/rows [--per-screen 6] [--crop-frac 0.4]

Rows use groundcua_it.py's schema: {"image", "instruction", "bbox" 0..1 of the view, "view", "kind", "app"}.
Targets come from the accessibility tree, never from a model, so every box is the element the instruction names.

A target must be:
- a clickable role;
- named, and unique on its screen (case-insensitive), so the instruction is unambiguous;
- visible in the pixels (the box is not one flat colour);
- not covered by another app's window higher in the X11 stack (an app's own popups count as its own);
- inside its app's open dialog or menu when one is open (what is under a popup is occluded but still "showing"),
  decided from the tree paths, not from geometry: a toolbar button under an open menu lies inside its box;
- from an app outside tools/datasets/held_out_apps.py (the Actor's unseen-app validation set);
- from the app the screen was collected for (SCREEN_APPS): not a leftover window or a link-opened browser.

Screens within --max-hamming bits (256-bit dHash) of an OSWorld-G, UI-Vision or ScreenSpot-Pro image are dropped,
like groundcua_it.py does. Evaluation files are only read to exclude rows.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
from typing import Any, Iterable

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "training" / "actor"))
from held_out_apps import HELD_OUT_APPS  # noqa: E402

CLICKABLE = {
    "push button": "button", "toggle button": "button", "menu item": "menu item", "check menu item": "menu item",
    "radio menu item": "menu item", "menu": "menu", "check box": "checkbox", "radio button": "option",
    "combo box": "drop-down", "link": "link", "page tab": "tab", "list item": "item", "table cell": "cell",
    "icon": "icon", "entry": "field", "text": "field", "spin button": "field", "slider": "slider",
    "tree item": "item", "table column header": "column header", "label": "label",
}
OVERLAY_ROLES = {"dialog", "alert", "file chooser", "popup menu", "color chooser", "font chooser"}
MENU_ITEM_ROLES = {"menu item", "check menu item", "radio menu item"}
TEMPLATES = {
    "button": ("Click the {n} button", "Press {n}", "Click \"{n}\""),
    "menu": ("Open the {n} menu", "Click the {n} menu"),
    "menu item": ("Choose {n} from the menu", "Click the \"{n}\" menu item"),
    "checkbox": ("Toggle the {n} checkbox", "Click the checkbox for {n}"),
    "option": ("Select the {n} option",),
    "drop-down": ("Open the {n} drop-down",),
    "link": ("Click the {n} link", "Follow the link \"{n}\""),
    "tab": ("Switch to the {n} tab", "Click the {n} tab"),
    "item": ("Click {n} in the list", "Select \"{n}\""),
    "cell": ("Click the cell {n}",),
    "icon": ("Click the {n} icon",),
    "field": ("Click in the {n} field", "Click the {n} box"),
    "slider": ("Click the {n} slider",),
    "column header": ("Click the {n} column header",),
    "label": ("Click \"{n}\"",),
}


HELD_OUT_KEYS = {h.split()[0].lower() for h in HELD_OUT_APPS}  # "VLC Media Player" -> "vlc"; AT-SPI says "vlc"


def held_out(app: str) -> bool:
    words = set("".join(ch if ch.isalnum() else " " for ch in app.lower()).split())
    return bool(words & HELD_OUT_KEYS)


def overlay_uids(elements: list[dict[str, Any]]) -> list[str]:
    """Tree paths of what is drawn on top: dialogs, and menus with showing items (an open menu; a closed menu-bar
    title has no showing items, because the snapshot skips hidden subtrees)."""
    out = []
    for e in elements:
        u = e.get("uid")
        if u is None:
            continue
        if e["role"] in OVERLAY_ROLES:
            out.append(u)
        elif e["role"] in ("menu", "popup menu") and any(
                o["role"] in MENU_ITEM_ROLES and o.get("uid", "").startswith(u + ".") for o in elements):
            out.append(u)
    return out


def under(uid: str, root: str) -> bool:
    return uid.startswith(root + ".")


def overlaps(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def covered(box: list[float], pid: int, windows: list[dict[str, Any]]) -> bool:
    """True when a window of another process lies above the element's own window and overlaps it.
    The element's window is the topmost one of its PID that contains the box's centre."""
    if not windows:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    own = [i for i, w in enumerate(windows) if w.get("pid") == pid and pid
           and w["bbox"][0] <= cx <= w["bbox"][2] and w["bbox"][1] <= cy <= w["bbox"][3]]
    if not own:
        return True  # no window of its own under it: not reliably on screen
    return any(w.get("pid") != pid and overlaps(box, w["bbox"]) for w in windows[own[-1] + 1:])


# collect.py's app label (the snapshot's file prefix) -> the AT-SPI application names that app reports.
# Targets come only from the app a screen was collected for: Thunderbird opens links in a separate Firefox
# process, and a leftover window (or the crash reporter) can sit on top of the next app's screens.
SCREEN_APPS = {
    "writer": ("soffice",), "calc": ("soffice",), "impress": ("soffice",),
    "chrome": ("google chrome",), "vscode": ("code",), "thunderbird": ("thunderbird",),
    "files": ("org.gnome.nautilus", "nautilus"), "settings": ("gnome-control-center",),
    "text-editor": ("gnome-text-editor", "org.gnome.texteditor"),
    "calculator": ("gnome-calculator", "org.gnome.calculator"),
}


def screen_label(stem: str) -> str:
    """"files-0024" -> "files"."""
    return stem.rsplit("-", 1)[0]


def candidates(snap: dict[str, Any], apps: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Unambiguous clickable elements of one snapshot, before the pixel check. With `apps`, only elements of
    those AT-SPI applications are targets; names are still checked for uniqueness against the whole screen."""
    w, h, els = snap["w"], snap["h"], snap["elements"]
    counts = collections.Counter(" ".join(e["name"].lower().split()) for e in els)
    overlays = overlay_uids(els)
    windows = snap.get("windows") or []
    out = []
    for e in els:
        name = " ".join(e["name"].split())
        kind = CLICKABLE.get(e["role"])
        if apps is not None and e.get("app", "").lower() not in apps:
            continue
        if (not kind or not (1 <= len(name) <= 60) or not any(ch.isalnum() for ch in name)
                or counts[name.lower()] != 1 or held_out(e.get("app", ""))):
            continue
        x0, y0, x1, y1 = e["bbox"]
        if (x1 - x0) * (y1 - y0) > 0.15 * w * h or (x1 - x0) < 4 or (y1 - y0) < 4:
            continue
        # the open dialog/menu rule applies within the element's own app (uids start with the app's index)
        app_root = e.get("uid", "").split(".")[0]
        own_overlays = [o for o in overlays if o.split(".")[0] == app_root]
        if own_overlays and not any(under(e.get("uid", ""), o) for o in own_overlays):
            continue
        if covered(e["bbox"], e.get("pid", 0), windows):
            continue
        out.append({**e, "name": name, "kind": kind})
    return out


def visible(pixels: np.ndarray, box: Iterable[float], min_std: float = 4.0) -> bool:
    """False when the box is one flat colour (an element the toolkit reports but nothing draws there)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    patch = pixels[max(0, y0):y1, max(0, x0):x1]
    return patch.size > 0 and float(patch.std()) >= min_std


def instruction(c: dict[str, Any], rng: random.Random) -> str:
    return rng.choice(TEMPLATES[c["kind"]]).format(n=c["name"])


def main(argv: list[str] | None = None) -> int:
    from PIL import Image

    import groundcua_it as GI
    from decontam import norm_text

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshots", type=pathlib.Path, required=True, help="dir of <stem>.png + <stem>.json")
    ap.add_argument("--eval-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--per-screen", type=int, default=6)
    ap.add_argument("--per-name", type=int, default=3, help="max rows per (app, name) over the whole corpus")
    ap.add_argument("--crop-frac", type=float, default=0.4)
    ap.add_argument("--max-hamming", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    refs, eval_texts = GI.eval_refs(a.eval_dir)
    ref_hashes = np.stack([h for h in map(GI._hash_ref, refs) if h is not None])
    stats: collections.Counter = collections.Counter()
    by_name: collections.Counter = collections.Counter()
    rows: list[dict[str, Any]] = []
    for js in sorted(a.snapshots.glob("*.json")):
        png = js.with_suffix(".png")
        if not png.is_file():
            continue
        snap = json.loads(js.read_text(encoding="utf-8"))
        if snap.get("overview"):  # windows drawn scaled: the boxes do not match the pixels
            stats["screen_overview"] += 1
            continue
        with Image.open(png) as im:
            if GI.min_hamming(GI.dhash(im), ref_hashes) <= a.max_hamming:
                stats["screen_near_eval"] += 1
                continue
            px = np.asarray(im.convert("L"), dtype=np.float32)
            w, h = im.size
        stats["screens"] += 1
        apps = SCREEN_APPS.get(screen_label(js.stem))
        if apps is None:
            stats["screen_unknown_app"] += 1
            continue
        cands = [c for c in candidates(snap, apps) if visible(px, c["bbox"])]
        rng.shuffle(cands)
        took = 0
        for c in cands:
            key = (c.get("app", ""), c["name"].lower())
            if took >= a.per_screen or by_name[key] >= a.per_name:
                continue
            text = instruction(c, rng)
            if norm_text(text) in eval_texts:
                stats["instruction_in_eval"] += 1
                continue
            nb = GI.norm_box(c["bbox"], w, h)
            if nb is None:
                continue
            rec = {"image": str(png.resolve()), "instruction": text, "bbox": nb, "view": None,
                   "kind": f"atspi-{c['kind'].replace(' ', '-')}", "app": screen_label(js.stem)}
            if rng.random() < a.crop_frac:
                cv = GI.crop_view(nb, w, h, rng.choice(GI.CROP_WIDTHS), rng)
                if cv:
                    rec["view"], rec["bbox"] = cv
            rec["bbox"] = [round(v, 5) for v in rec["bbox"]]
            rows.append(rec)
            by_name[key] += 1
            took += 1
        stats["rows"] += took
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats_d = {**stats, "by_app": dict(collections.Counter(r["app"] for r in rows)),
               "by_kind": dict(collections.Counter(r["kind"] for r in rows))}
    (a.out / "stats.json").write_text(json.dumps(stats_d, indent=1) + "\n")
    print(json.dumps(stats_d, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
