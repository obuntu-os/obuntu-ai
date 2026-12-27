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
INTERACTIVE_ROLES = {k for k in CLICKABLE if k != "label"}
ICON_CANDIDATE_ROLES = {"push button", "toggle button", "icon", "menu", "page tab", "check box", "radio button"}
RECOVERY_MARKERS = {"recover selected", "discard all", "libreoffice document recovery", "status of recovered documents:"}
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


def same_widget(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when two AT-SPI nodes represent the same visual control (e.g. a GTK4 button and its child label)."""
    ua, ub = a.get("uid", ""), b.get("uid", "")
    if ua and ub and (ua == ub or ua.startswith(ub + ".") or ub.startswith(ua + ".")):
        return True
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if ix1 > ix0 and iy1 > iy0:
        inter = (ix1 - ix0) * (iy1 - iy0)
        area_min = max(1.0, min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)))
        if inter / area_min >= 0.5:
            return True
    return False


def is_recovery_screen(elements: list[dict[str, Any]]) -> bool:
    """True when a LibreOffice Document Recovery dialog is open on the screen."""
    for e in elements:
        n = " ".join((e.get("name") or "").lower().split())
        if n in RECOVERY_MARKERS or ("document recovery" in n and "libreoffice" in n):
            return True
    return False


def is_concatenated_container(el: dict[str, Any], els: list[dict[str, Any]]) -> bool:
    """True when a clickable container encloses >=2 distinct smaller interactive descendants (e.g. GTK4 composite row)."""
    uid = el.get("uid", "")
    if not uid:
        return False
    ax0, ay0, ax1, ay1 = el["bbox"]
    area = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    kids = 0
    for o in els:
        ouid = o.get("uid", "")
        if not ouid.startswith(uid + ".") or o.get("role") not in INTERACTIVE_ROLES:
            continue
        bx0, by0, bx1, by1 = o["bbox"]
        barea = (bx1 - bx0) * (by1 - by0)
        if barea > 0 and barea < 0.75 * area:
            kids += 1
            if kids >= 2:
                return True
    return False


def element_context(el: dict[str, Any], uid_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Extract clean ancestor names/roles, toolbar flag, and icon-size heuristic from the AT-SPI tree."""
    uid = el.get("uid", "")
    parts = uid.split(".")
    anc_names: list[str] = []
    anc_roles: list[str] = []
    window_title = ""
    for k in range(1, len(parts)):
        anc = uid_map.get(".".join(parts[:k]))
        if not anc:
            continue
        r = anc.get("role", "")
        n = " ".join((anc.get("name") or "").split())
        anc_roles.append(r)
        if r == "frame" and n and not window_title:
            window_title = n[:100]
        if n and n != el.get("name") and (not anc_names or anc_names[-1] != n):
            anc_names.append(n[:80])
    x0, y0, x1, y1 = el["bbox"]
    bw, bh = x1 - x0, y1 - y0
    in_toolbar = ("tool bar" in anc_roles) or any("toolbar" in a.lower() for a in anc_names)
    is_icon = (
        el.get("role") in ICON_CANDIDATE_ROLES
        and bw <= 68
        and bh <= 68
        and (in_toolbar or el.get("app", "").lower() == "gnome-shell" or max(bw, bh) <= 48)
    )
    return {
        "ancestors": anc_names[-4:],
        "window_title": window_title,
        "in_toolbar": in_toolbar,
        "is_icon": is_icon,
    }


def spatial_neighbor(
    target: dict[str, Any],
    peers: list[dict[str, Any]],
    max_gap: float = 160.0,
) -> dict[str, Any] | None:
    """Find a geometrically verified, unambiguous adjacent landmark for `target`.

    Returns {"relation", "landmark", "landmark_kind", "landmark_bbox"} only when the landmark is the unique
    closest interactive peer in that cardinal direction on the same row/column with no intervening peer.
    """
    tx0, ty0, tx1, ty1 = target["bbox"]
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    tw, th = tx1 - tx0, ty1 - ty0
    t_app = target.get("app", "").lower()

    best: tuple[float, dict[str, Any]] | None = None
    for p in peers:
        if p is target or same_widget(target, p):
            continue
        if p.get("app", "").lower() != t_app:
            continue
        pname = p.get("name", "")
        if not (2 <= len(pname) <= 40) or pname.lower() == target["name"].lower():
            continue
        px0, py0, px1, py1 = p["bbox"]
        pcx, pcy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        pw, ph = px1 - px0, py1 - py0

        rel = None
        gap = 0.0
        if abs(tcy - pcy) <= max(14.0, 0.45 * min(th, ph)) and px1 <= tx0 + 4:
            gap = max(0.0, tx0 - px1)
            if gap <= max_gap:
                rel = "immediately to the right of"
        elif abs(tcy - pcy) <= max(14.0, 0.45 * min(th, ph)) and tx1 <= px0 + 4:
            gap = max(0.0, px0 - tx1)
            if gap <= max_gap:
                rel = "immediately to the left of"
        elif abs(tcx - pcx) <= max(18.0, 0.5 * min(tw, pw)) and py1 <= ty0 + 4:
            gap = max(0.0, ty0 - py1)
            if gap <= max_gap:
                rel = "directly below"
        elif abs(tcx - pcx) <= max(18.0, 0.5 * min(tw, pw)) and ty1 <= py0 + 4:
            gap = max(0.0, py0 - ty1)
            if gap <= max_gap:
                rel = "directly above"
        if rel is None:
            continue

        blocked = False
        for q in peers:
            if q is target or q is p or same_widget(q, target) or same_widget(q, p):
                continue
            qx0, qy0, qx1, qy1 = q["bbox"]
            qcx, qcy = 0.5 * (qx0 + qx1), 0.5 * (qy0 + qy1)
            if rel in ("immediately to the right of", "immediately to the left of"):
                lo, hi = min(pcx, tcx), max(pcx, tcx)
                if lo < qcx < hi and abs(qcy - 0.5 * (tcy + pcy)) <= max(18.0, 0.6 * max(th, ph)):
                    blocked = True
                    break
            else:
                lo, hi = min(pcy, tcy), max(pcy, tcy)
                if lo < qcy < hi and abs(qcx - 0.5 * (tcx + pcx)) <= max(24.0, 0.6 * max(tw, pw)):
                    blocked = True
                    break
        if blocked:
            continue
        score = gap + 0.1 * len(pname)
        if best is None or score < best[0]:
            best = (score, {
                "relation": rel,
                "landmark": pname,
                "landmark_kind": p.get("kind", "control"),
                "landmark_bbox": [px0, py0, px1, py1],
            })
    return best[1] if best else None


def candidates(
    snap: dict[str, Any],
    apps: tuple[str, ...] | None = None,
    *,
    include_labels: bool = True,
    include_shell: bool = False,
    skip_recovery: bool = False,
    deduplicate_widgets: bool = True,
) -> list[dict[str, Any]]:
    """Unambiguous clickable elements of one snapshot, before the pixel check. With `apps`, only elements of
    those AT-SPI applications are targets; names are still checked for uniqueness against the whole screen."""
    w, h, els = snap["w"], snap["h"], snap["elements"]
    if skip_recovery and is_recovery_screen(els):
        return []
    by_name: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in els:
        norm = " ".join(e["name"].lower().split())
        if norm:
            by_name[norm].append(e)
    overlays = overlay_uids(els)
    windows = snap.get("windows") or []
    allowed_roles = CLICKABLE if include_labels else {k: v for k, v in CLICKABLE.items() if k != "label"}
    out = []
    for e in els:
        name = " ".join(e["name"].split())
        kind = allowed_roles.get(e["role"])
        app_l = e.get("app", "").lower()
        is_shell = app_l == "gnome-shell"
        if apps is not None and app_l not in apps and not (include_shell and is_shell):
            continue
        if not kind or not (1 <= len(name) <= 60) or not any(ch.isalnum() for ch in name) or held_out(e.get("app", "")):
            continue
        others = by_name[name.lower()]
        if deduplicate_widgets:
            if any(not same_widget(e, o) for o in others):
                continue
        else:
            if len(others) != 1:
                continue
        x0, y0, x1, y1 = e["bbox"]
        if (x1 - x0) * (y1 - y0) > 0.15 * w * h or (x1 - x0) < 4 or (y1 - y0) < 4:
            continue
        if not include_labels and is_concatenated_container(e, els):
            continue
        # the open dialog/menu rule applies within the element's own app (uids start with the app's index)
        app_root = e.get("uid", "").split(".")[0]
        own_overlays = [o for o in overlays if o.split(".")[0] == app_root]
        if own_overlays and not any(under(e.get("uid", ""), o) for o in own_overlays):
            continue
        if is_shell:
            if any(win.get("pid", 0) != 0 and overlaps(e["bbox"], win["bbox"]) for win in windows):
                continue
        elif covered(e["bbox"], e.get("pid", 0), windows):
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


def all_eval_refs(eval_dir: pathlib.Path) -> tuple[list[tuple[str, bytes | None]], set[str]]:
    """Images and instructions of desktop benchmarks (OSWorld-G, UI-Vision, ScreenSpot-Pro, ScreenSpot-v2, groundcua-dev)."""
    import bench_industry as BI
    import groundcua_it as GI
    from decontam import norm_text

    refs_list, eval_texts = GI.eval_refs(eval_dir)
    refs = dict(refs_list)
    ss2 = eval_dir / "screenspot-v2"
    if ss2.is_dir():
        for i, it in enumerate(BI.load_screenspot_v2(ss2)):
            refs.setdefault(str(it.get("image") or f"ss2-{i}"), it.get("image_bytes"))
            eval_texts.add(norm_text(it["instruction"]))
    gdev = eval_dir / "groundcua-dev"
    if (gdev / "dev.jsonl").is_file():
        for it in BI.load_groundcua_dev(gdev):
            eval_texts.add(norm_text(it["instruction"]))
    return list(refs.items()), eval_texts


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
    ap.add_argument("--no-labels", action="store_true", help="exclude static label role targets")
    ap.add_argument("--include-shell", action="store_true", help="also include unobstructed gnome-shell dock/top-bar controls")
    ap.add_argument("--skip-recovery", action="store_true", help="skip LibreOffice Document Recovery screens")
    ap.add_argument("--emit-meta", action="store_true", help="include AT-SPI context and verified spatial neighbor hints for rewriting")
    ap.add_argument("--shuffle", action="store_true", help="shuffle output rows across apps/screens")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    refs, eval_texts = all_eval_refs(a.eval_dir)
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
        if a.skip_recovery and is_recovery_screen(snap.get("elements", [])):
            stats["screen_recovery"] += 1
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
        cands = [
            c for c in candidates(
                snap, apps,
                include_labels=not a.no_labels,
                include_shell=a.include_shell,
                skip_recovery=a.skip_recovery,
            )
            if visible(px, c["bbox"])
        ]
        uid_map = {e.get("uid", ""): e for e in snap.get("elements", []) if e.get("uid")}
        rng.shuffle(cands)
        if a.emit_meta:
            cands.sort(key=lambda c: (not element_context(c, uid_map)["is_icon"], rng.random()))
        took = 0
        for c in cands:
            c_app = "gnome-shell" if c.get("app", "").lower() == "gnome-shell" else screen_label(js.stem)
            key = (c_app, c["name"].lower())
            if took >= a.per_screen or by_name[key] >= a.per_name:
                continue
            text = instruction(c, rng)
            if norm_text(text) in eval_texts:
                stats["instruction_in_eval"] += 1
                continue
            nb = GI.norm_box(c["bbox"], w, h)
            if nb is None:
                continue
            rec: dict[str, Any] = {
                "image": str(png.resolve()), "instruction": text, "bbox": nb, "view": None,
                "kind": f"atspi-{c['kind'].replace(' ', '-')}", "app": c_app,
            }
            if a.emit_meta:
                ctx = element_context(c, uid_map)
                rec["meta"] = {
                    "name": c["name"],
                    "role": c["role"],
                    "kind": c["kind"],
                    "desc": c.get("desc", ""),
                    "ancestors": ctx["ancestors"],
                    "window_title": ctx["window_title"],
                    "in_toolbar": ctx["in_toolbar"],
                    "is_icon": ctx["is_icon"],
                    "spatial": spatial_neighbor(c, cands),
                    "screen_size": [w, h],
                    "full_bbox": [round(v, 5) for v in nb],
                }
            if rng.random() < a.crop_frac:
                cv = GI.crop_view(nb, w, h, rng.choice(GI.CROP_WIDTHS), rng)
                if cv:
                    rec["view"], rec["bbox"] = cv
            rec["bbox"] = [round(v, 5) for v in rec["bbox"]]
            rows.append(rec)
            by_name[key] += 1
            took += 1
        stats["rows"] += took
    if a.shuffle:
        rng.shuffle(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats_d = {**stats, "by_app": dict(collections.Counter(r["app"] for r in rows)),
               "by_kind": dict(collections.Counter(r["kind"] for r in rows))}
    (a.out / "stats.json").write_text(json.dumps(stats_d, indent=1) + "\n")
    print(json.dumps(stats_d, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
