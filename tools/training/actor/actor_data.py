#!/usr/bin/env python3
"""Obuntu actor v0: shared data helpers (prompt formats, Gym-step mapping) and the training-mix builder.

    actor_data.py build --out ~/obuntu-models/actor-v0/data [--n-gym-repeat 2]

Sources (commercial-use licences only, checked 2026-12-16):
  ServiceNow/GroundCUA  MIT         human-annotated desktop screenshots (87 open-source apps); training apps only,
                                    HELD_OUT_APPS are kept for a public validation split
  OS-Atlas Linux        Apache-2.0  desktop_domain/linux_* grounding
  Obuntu Gym train.jsonl            own, synthetic; oracle shell/API steps mapped to Pilot actions (set,
                                    open_url, open_app, focus_window, wait, done); eval.jsonl is EVAL_ONLY
Never used: OSWorld, WindowsAgentArena, ScreenSpot(-Pro), the EVAL_ONLY Obuntu grounding captures, Gym eval.

Modes (all answer with one Pilot JSON action, `computer/providers/jsonplan.py`):
  elements  ELEMENTS_SYSTEM + goal + element list, no image         -> {"action":"click","element_id":"e7",...}
  pixels    PIXELS_SYSTEM + screenshot (+ optional element list)    -> {"action":"click","x":512,"y":88,...}
  native    the base model's own grounding prompt (keeps its habit)  -> (512, 88)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools/datasets"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer.providers.jsonplan import ELEMENTS_SYSTEM, PIXELS_SYSTEM  # noqa: E402
import grounding_public as gp  # noqa: E402
from decontam import Decontaminator  # noqa: E402

GROUNDCUA = pathlib.Path("/root/obuntu-models/data/public/GroundCUA")
OSATLAS_REC = pathlib.Path("/root/obuntu-models/data/grounding/osatlas-linux/records.jsonl")
GYM = _paths.models_dir() / "gym/trajectories"
EVAL_SOURCES = [
    "/root/obuntu-models/data/grounding/cap-20261215-223635",     # Obuntu grounding set (EVAL_ONLY)
    GYM / "eval.jsonl",
    "/root/obuntu-models/s2-evalsets",
    "/root/obuntu-models/grounding-eval",
]
OWL_PROMPT = ("You are a GUI agent. Locate the screen element for this instruction and answer only with its "
              "click point as (x, y) in relative coordinates from 0 to 1000.\nInstruction: {instr}")
# six whole applications never trained on: public validation of the actor on apps it has not seen
HELD_OUT_APPS = ("Anki", "Blender", "GIMP", "Geany", "Signal", "VLC Media Player")
ROLE = {"Button": "button", "Input Elements": "text field", "Menu": "menu item", "Navigation": "navigation",
        "Sidebar": "sidebar item", "Information Display": "label", "Visual Elements": "image", "Others": "element",
        "": "element"}
GOALS = ("Click {n}", "Click on {n}", "Press {n}", "Open {n}", "Select {n}", "Choose {n}", "Hit {n}", "Go to {n}")
TYPE_GOALS = ("Type {t} in {n}", "Enter {t} into {n}", "Write {t} in the {n} box", "Put {t} in {n}")
TYPE_TEXTS = ("hello", "meeting notes", "quarterly report", "weather in London", "42", "invoice 2031",
              "john@example.com", "my project", "budget", "holiday ideas")


def _say(prefix: str, name: str) -> str:
    return f"{prefix} {name[:32]}"


def j(**kw) -> str:
    return json.dumps(kw, ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------- element lists
def elem_block(elems: list[dict], goal_note: str = "") -> str:
    """Same shape as perception.format_for_model: [id] role "name"."""
    lines = ["<screen untrusted>", "ACTIVE WINDOW: none", f"PERCEPTION: atspi ({len(elems)} elements)",
             "ELEMENTS (pick an ID like b1/e1/t1 — NEVER guess pixel coords):"]
    for e in elems:
        lines.append(f"  [{e['id']}] {e['role']} \"{e['name'][:64]}\"")
    lines.append("</screen>")
    return "\n".join(lines)


def user_prompt(goal: str, block: str, history: list[str], with_image: bool) -> str:
    hist = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(history[-8:])) or "(none yet)"
    parts = [f"GOAL: {goal}", f"STEP: {len(history) + 1}", f"HISTORY:\n{hist}", block]
    if with_image:
        parts.append("A screenshot of the current screen is attached.")
    parts.append("Return ONE JSON object for the next action.")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- GroundCUA screens
def load_screens(rng: random.Random, apps_per: int, held_out: bool) -> list[dict]:
    """One dict per screenshot: image, size, app, elements [{name, role, bbox}] (usable, unique names first)."""
    out = []
    by_app: dict[str, list[pathlib.Path]] = {}
    for jf in sorted((GROUNDCUA / "data").glob("*/*.json")):
        by_app.setdefault(jf.parent.name, []).append(jf)
    for app, files in sorted(by_app.items()):
        if (app in HELD_OUT_APPS) != held_out:
            continue
        rng.shuffle(files)
        got = 0
        for jf in files:
            if got >= apps_per:
                break
            try:
                ann = json.loads(jf.read_text())
            except (OSError, ValueError):
                continue
            if not ann:
                continue
            img = GROUNDCUA / "images" / ann[0]["image_path"]
            size = gp.image_size(img)
            if not size:
                continue
            w, h = size
            els = []
            for a in ann:
                nm = gp.clean_name(a.get("text", ""))
                if a.get("bbox") and len(a["bbox"]) == 4 and gp.usable(nm, a["bbox"], w, h):
                    els.append({"name": nm, "role": ROLE.get(a.get("category") or "", "element"),
                                "bbox": [round(v) for v in a["bbox"]]})
            names = [e["name"].lower() for e in els]
            uniq = [e for e in els if names.count(e["name"].lower()) == 1]
            if len(uniq) < 4:
                continue
            out.append({"image": str(img), "w": w, "h": h, "app": app, "elements": els, "unique": uniq})
            got += 1
    return out


def norm_pt(e: dict, w: int, h: int) -> tuple[int, int]:
    x0, y0, x1, y1 = e["bbox"]
    return round((x0 + x1) / 2 / w * 1000), round((y0 + y1) / 2 / h * 1000)


def box_norm(e: dict, w: int, h: int) -> list[int]:
    x0, y0, x1, y1 = e["bbox"]
    return [round(x0 / w * 1000), round(y0 / h * 1000), round(x1 / w * 1000), round(y1 / h * 1000)]


def pick_list(scr: dict, target: dict, rng: random.Random, cap: int = 40) -> list[dict]:
    names = {target["name"].lower()}
    pool = [e for e in scr["elements"] if e["name"].lower() not in names]
    rng.shuffle(pool)
    pool = pool[: cap - 1] + [target]
    pool.sort(key=lambda e: (e["bbox"][1] // 40, e["bbox"][0]))        # reading order
    return [dict(e, id=f"e{i + 1}") for i, e in enumerate(pool)]


def rec_elements(scr: dict, rng: random.Random, kind: str) -> dict:
    """kind: click | type (text-only element mode)."""
    if kind == "type":
        cand = [e for e in scr["unique"] if e["role"] == "text field"] or None
        if not cand:
            return {}
        tgt = rng.choice(cand)
        txt = rng.choice(TYPE_TEXTS)
        goal = rng.choice(TYPE_GOALS).format(t=f'"{txt}"', n=tgt["name"])
    else:
        tgt = rng.choice(scr["unique"])
        goal = rng.choice(GOALS).format(n=tgt["name"])
    lst = pick_list(scr, tgt, rng)
    eid = next(e["id"] for e in lst if e is not None and e["name"] == tgt["name"] and e["bbox"] == tgt["bbox"])
    if kind == "type":
        ans = j(action="type", element_id=eid, text=txt, submit=False, say=_say("Typing into", tgt["name"]))
    else:
        ans = j(action="click", element_id=eid, say=_say("Clicking", tgt["name"]))
    return {"mode": "elements", "image": None, "system": ELEMENTS_SYSTEM,
            "user": user_prompt(goal, elem_block(lst), [], False), "answer": ans, "src": f"groundcua/{scr['app']}",
            "text": goal, "gold_elem": eid}


def rec_pixels(scr: dict, rng: random.Random, with_list: bool) -> dict:
    tgt = rng.choice(scr["unique"])
    goal = rng.choice(GOALS).format(n=tgt["name"])
    x, y = norm_pt(tgt, scr["w"], scr["h"])
    block = elem_block(pick_list(scr, tgt, rng)) if with_list else "<screen untrusted>\nACTIVE WINDOW: none\n</screen>"
    return {"mode": "pixels", "image": scr["image"], "system": PIXELS_SYSTEM,
            "user": user_prompt(goal, block, [], True), "src": f"groundcua/{scr['app']}", "text": goal,
            "answer": j(action="click", x=x, y=y, say=_say("Clicking", tgt["name"])),
            "box_norm": box_norm(tgt, scr["w"], scr["h"])}


def rec_native(scr: dict, rng: random.Random) -> dict:
    tgt = rng.choice(scr["unique"])
    goal = rng.choice(gp.TEMPLATES if tgt["role"] != "element" else [t for t in gp.TEMPLATES if "{role}" not in t])
    goal = goal.format(name=tgt["name"], role=tgt["role"]).replace("  ", " ")
    x, y = norm_pt(tgt, scr["w"], scr["h"])
    return {"mode": "native", "image": scr["image"], "system": None, "user": OWL_PROMPT.format(instr=goal),
            "answer": f"({x}, {y})", "src": f"groundcua/{scr['app']}", "text": goal,
            "box_norm": box_norm(tgt, scr["w"], scr["h"])}


def rec_osatlas(r: dict, rng: random.Random, native: bool) -> dict:
    x, y = r["target"]["point_norm"]
    if native:
        return {"mode": "native", "image": r["image"], "system": None, "user": OWL_PROMPT.format(instr=r["instruction"]),
                "answer": f"({x}, {y})", "src": "osatlas/linux", "text": r["instruction"]}
    goal = r["instruction"]
    return {"mode": "pixels", "image": r["image"], "system": PIXELS_SYSTEM,
            "user": user_prompt(goal, "<screen untrusted>\nACTIVE WINDOW: none\n</screen>", [], True),
            "answer": j(action="click", x=x, y=y, say=_say("Clicking", r["target"]["name"])), "src": "osatlas/linux",
            "text": goal}


# --------------------------------------------------------------------------- Gym mapping
_Q = r"""['"]?"""


def map_cmd(cmd: str) -> dict | None:
    """One oracle shell/API command -> the Pilot action a GUI-level agent would take, or None (no equivalent)."""
    c = cmd.strip()
    m = re.match(r"obuntu-do\s+(\S+)\s+(\S+?)(?:\s*>|\s*$|\s+\|\|)", c)
    if m:
        return {"action": "set", "capability": m.group(1), "value": m.group(2)}
    m = re.match(r"obuntu-theme-set\s+(\S+)", c)
    if m:
        return {"action": "set", "capability": "appearance.theme", "value": m.group(1)}
    m = re.match(r"\$GYMCTL open-url\s+'?(\S+?)'?\s*$", c)
    if m:
        return {"action": "open_url", "text": m.group(1)}
    if c.startswith("$GYMCTL spawn xdg-open"):
        return {"action": "open_app", "target": "browser"}
    m = re.match(r"\$GYMCTL spawn ([A-Za-z0-9._-]+)\s*$", c)
    if m:
        return {"action": "open_app", "target": m.group(1)}
    m = re.match(r"d=\$\(dpkg -L (\S+)", c)
    if m:
        return {"action": "open_app", "target": m.group(1)}
    m = re.match(r"hyprctl dispatch focuswindow class:(\S+)", c)
    if m:
        return {"action": "focus_window", "target": m.group(1)}
    if c.startswith("$GYMCTL wait-window") or c.startswith("$GYMCTL wait-visited") or re.match(r"sleep \d+", c):
        return {"action": "wait"}
    return None


def action_json(a: dict) -> str:
    say = {"set": f"Setting {a.get('capability', '')}", "open_url": "Opening the page", "open_app": "Opening the app",
           "focus_window": "Focusing the window", "wait": "Waiting for it", "done": "Done"}[a["action"]]
    return j(**a, say=say) if a["action"] != "done" else j(action="done", text="Finished", say="Done")


def gym_obs_block(obs: dict) -> str:
    els = (obs.get("elements") or [])[:40]
    wins = " | ".join(f"{w.get('class', '?')}(ws:?)" for w in (obs.get("windows") or [])[:8])
    lines = ["<screen untrusted>", "ACTIVE WINDOW: " + (f"{obs['active'].get('class', '?')}" if obs.get("active") else "none")]
    if wins:
        lines.append("OPEN WINDOWS: " + wins)
    lines += [f"PERCEPTION: {', '.join(obs.get('tiers') or [])} ({len(els)} elements)",
              "ELEMENTS (pick an ID like b1/e1/t1 — NEVER guess pixel coords):"]
    for e in els:
        lines.append(f"  [{e['id']}] {e['role']} \"{(e.get('name') or '')[:64]}\"")
    lines.append("</screen>")
    return "\n".join(lines)


def hist_line(a: dict) -> str:
    return " ".join(str(v) for k, v in a.items() if k in ("action", "capability", "value", "text", "target"))


def gym_steps(path: pathlib.Path, wait_keep: float = 1.0) -> list[dict]:
    """Step-level rows from Gym trajectories: mapped steps + a final `done` when every step mapped."""
    rows = []
    wrng = random.Random(5)
    for ln in open(path):
        r = json.loads(ln)
        hist: list[str] = []
        mapped_all = True
        for s in r["steps"]:
            a = map_cmd(s["action"].get("cmd", ""))
            if a is None:
                mapped_all = False
                continue
            hist_snapshot = list(hist)
            hist.append(hist_line(a))
            if a["action"] == "wait" and wrng.random() > wait_keep:      # waits are trivial; keep a share
                continue
            rows.append({"mode": "elements", "image": None, "system": ELEMENTS_SYSTEM,
                         "user": user_prompt(r["goal"], gym_obs_block(s["obs"]), hist_snapshot, False), "gold": a,
                         "answer": action_json(a), "src": f"gym/{r['family']}", "text": r["goal"], "task": r["id"]})
        if mapped_all and r["steps"] and r.get("verdict", {}).get("passed", True):
            fin = r.get("final_obs") or r["steps"][-1]["obs"]
            rows.append({"mode": "elements", "image": None, "system": ELEMENTS_SYSTEM,
                         "user": user_prompt(r["goal"], gym_obs_block(fin), hist, False), "gold": {"action": "done"},
                         "answer": action_json({"action": "done"}), "src": f"gym/{r['family']}", "text": r["goal"],
                         "task": r["id"]})
    return rows


# --------------------------------------------------------------------------- build
def build(out: pathlib.Path, n_images: int, gym_repeat: int, wait_keep: float = 1.0, seed: int = 11) -> None:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    screens = load_screens(rng, n_images, held_out=False)
    rng.shuffle(screens)
    rows: list[dict] = []
    for i, scr in enumerate(screens):
        k = i % 8
        if k in (0, 1, 2):                                   # text-only element mode: 3/8
            r = rec_elements(scr, rng, "click")
        elif k == 3:
            r = rec_elements(scr, rng, "type") or rec_elements(scr, rng, "click")
        elif k in (4, 5):
            r = rec_pixels(scr, rng, with_list=False)
        elif k == 6:
            r = rec_pixels(scr, rng, with_list=True)
        else:
            r = rec_native(scr, rng)
        rows.append(r)
    for i, scr in enumerate(screens[: len(screens) // 3]):   # extra native grounding keeps the base behaviour
        rows.append(rec_native(scr, rng))
    os_rows = [json.loads(l) for l in open(OSATLAS_REC)]
    rng.shuffle(os_rows)
    for i, r in enumerate(os_rows[:320]):
        rows.append(rec_osatlas(r, rng, native=(i % 2 == 0)))
    gym = gym_steps(GYM / "train.jsonl", wait_keep)
    for _ in range(gym_repeat):
        rows.extend(gym)
    held = []
    for scr in load_screens(random.Random(seed + 1), 14, held_out=True):
        held.append(rec_native(scr, rng))
    held_el = []
    for scr in load_screens(random.Random(seed + 2), 14, held_out=True):
        held_el.append(rec_elements(scr, rng, "click"))

    # decontamination against every eval set; the check runs on the instruction/goal text and image hashes
    dc = Decontaminator(EVAL_SOURCES)
    kept, dropped = [], {}
    for r in rows:
        probe = {"instruction": r["text"], "image": r["image"]}
        why = dc.why_drop(probe, pathlib.Path("."))
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        else:
            kept.append(r)
    rng.shuffle(kept)
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    (out / "val_public_native.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
    (out / "val_public_elements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held_el))
    by = {}
    for r in kept:
        k = (r["src"].split("/")[0], r["mode"])
        by[f"{k[0]}:{k[1]}"] = by.get(f"{k[0]}:{k[1]}", 0) + 1
    card = {"train_rows": len(kept), "by_source_mode": by, "decontam_dropped": dropped,
            "decontam_eval_sources": [str(s) for s in EVAL_SOURCES], "eval_images_hashed": len(dc.images),
            "eval_texts": len(dc.texts), "held_out_apps": list(HELD_OUT_APPS),
            "groundcua_screens_used": len(screens), "gym_train_step_rows": len(gym), "gym_repeat": gym_repeat, "gym_wait_keep": wait_keep,
            "val_public_native": len(held), "val_public_elements": len([h for h in held_el if h]),
            "licences": {"groundcua": "MIT", "osatlas-linux": "Apache-2.0", "obuntu-gym": "MIT (own, synthetic)"}}
    (out / "mix-card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--images-per-app", type=int, default=18)
    ap.add_argument("--gym-repeat", type=int, default=2)
    ap.add_argument("--gym-wait-keep", type=float, default=1.0, help="share of trivial `wait` steps kept in training")
    a = ap.parse_args(argv)
    build(a.out, a.images_per_app, a.gym_repeat, a.gym_wait_keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
