#!/usr/bin/env python3
"""Rewrite GNOME VM AT-SPI rows into hard OSWorld-G-style functional, icon, spatial, and toolbar instructions.

    rewrite_rows.py --rows DIR/train.jsonl --eval-dir ~/obuntu-models/benchmarks \
        --server http://127.0.0.1:18105/v1 --out DIR/hard.jsonl [--cache DIR/rewrites.jsonl]

Takes rows emitted by `build_rows.py --emit-meta` and:
  1. Queries a local OpenAI-compatible LLM (e.g. cached Qwen3.5-4B / Qwen3-8B via llama-server) ONCE per unique
     control signature `(app, role, name, desc, container)` to produce functional and intent-based grounding
     instructions that describe WHAT the control does without trivially quoting its label.
  2. Synthesises geometrically verified spatial instructions whenever `meta.spatial` has a confirmed adjacent
     landmark (ensuring any crop view contains both target and landmark, or keeping full-screen).
  3. Re-checks every generated instruction against ALL desktop benchmarks (OSWorld-G, UI-Vision, ScreenSpot-Pro,
     ScreenSpot-v2, groundcua-dev) and drops any match or held-out app.
  4. Emits shuffled GRPO-ready rows (with 45% cascade crops for non-spatial rows) in `groundcua_it.py`'s schema.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import pathlib
import random
import re
import sys
import time
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "training" / "actor"))
import build_rows as BR  # noqa: E402
from decontam import is_eval_path, norm_text  # noqa: E402

APP_FRIENDLY = {
    "writer": "LibreOffice Writer",
    "calc": "LibreOffice Calc",
    "impress": "LibreOffice Impress",
    "chrome": "Google Chrome",
    "vscode": "Visual Studio Code",
    "thunderbird": "Mozilla Thunderbird",
    "files": "GNOME Files (Nautilus)",
    "settings": "Ubuntu GNOME Settings",
    "text-editor": "GNOME Text Editor",
    "calculator": "GNOME Calculator",
    "gnome-shell": "Ubuntu GNOME Desktop",
}

SYS_PROMPT = (
    "You write concise, UNAMBIGUOUS desktop UI grounding instructions for training a GUI click agent on Ubuntu Linux.\n"
    "Given one UI control's app, role, name, tooltip description, and container/toolbar context, output ONLY a JSON "
    "object with keys:\n"
    '- "functional": 1 short imperative instruction (6-16 words) describing WHAT clicking this control DOES or the '
    "user's goal. For toolbar/action icons (e.g. Bold, Reload, AutoFilter, Align Center, New Tab), paraphrase the "
    "action naturally. CRITICAL: the instruction MUST uniquely distinguish THIS control from sibling controls — if "
    "the control is a specific choice, direction, app, panel, or option (like Left/Right, Light/Dark, Sound, "
    "Characters, UTF-8), keep that distinguishing concept so no sibling control could match.\n"
    '- "intent": 1 alternative natural-language user request (6-16 words) that ALSO uniquely identifies THIS exact '
    "control (never vague like 'select the cell' or 'toggle the setting' without saying which one).\n"
    '- "skip": true ONLY if the control name is meaningless internal junk (like \"_2\", or a broken concatenated '
    "string of multiple controls); otherwise false.\n"
    "Rules: never invent coordinates, never hallucinate colors/shapes, no commentary outside the JSON object."
)

BAD_PHRASES = re.compile(
    r"(<think>|```|\(\s*\d+\s*,\s*\d+\s*\)|as an ai|cannot determine|not enough information|placeholder|lorem ipsum)",
    re.I,
)
CELL_RE = re.compile(r"^[A-Z]{1,2}[1-9]\d{0,2}$")
FILE_RE = re.compile(r"^(/home/|\S+\.(txt|csv|ods|odt|odp|py|md|html|json|png|pdf))$", re.I)
CALC_KEY_RE = re.compile(r"^[0-9+\-*/=.,()%C]$")
DISTINGUISHING_WORDS = {
    "left", "right", "top", "bottom", "up", "down", "light", "dark",
    "ascending", "descending", "horizontal", "vertical", "before", "after",
    "next", "previous", "back", "forward", "first", "last", "in", "out",
}
SPATIAL_TEMPLATES = (
    'Click the {tkind} {rel} "{landmark}"',
    'Select the {tkind} {rel} the "{landmark}" {lkind}',
    'Locate the {tkind} positioned {rel} "{landmark}"',
)
SKIP_EXACT_NAMES = {
    "minimize", "maximize", "close", "restore", "ok", "cancel", "yes", "no",
}


def deterministic_rewrite(row: dict[str, Any]) -> dict[str, Any] | None:
    """Handle inherently named/positional controls (spreadsheet cells, file paths, calc keys) without LLM ambiguity."""
    m = row.get("meta") or {}
    name = str(m.get("name") or "").strip()
    role = str(m.get("role") or "")
    app = str(row.get("app") or "")
    if role == "table cell" and CELL_RE.match(name):
        return {
            "skip": False,
            "functional": f"Select spreadsheet cell {name} in the worksheet",
            "intent": f"Click cell {name} in the Calc table to inspect or edit it",
        }
    if FILE_RE.match(name):
        base = pathlib.Path(name).name
        if name.startswith("/home/"):
            return {
                "skip": False,
                "functional": f"Open the {base} folder from the file manager sidebar",
                "intent": f"Navigate to the {base} directory in the left sidebar",
            }
        return {
            "skip": False,
            "functional": f"Select the file {base} in the current folder view",
            "intent": f"Click on {base} in the file list",
        }
    if app == "calculator" and CALC_KEY_RE.match(name):
        if name == "C":
            return {
                "skip": False,
                "functional": "Clear the current calculation in the calculator",
                "intent": "Press the clear button on the calculator keypad",
            }
        return {
            "skip": False,
            "functional": f"Enter {name} on the calculator keypad",
            "intent": f"Press the {name} key in the calculator",
        }
    return None


def passes_specificity(instr: str, ctrl_name: str) -> bool:
    """Ensure a directional/choice control (e.g. 'Left', 'Dark') did not lose its distinguishing word."""
    words = {w.lower() for w in re.findall(r"[a-zA-Z]+", ctrl_name)}
    req = words & DISTINGUISHING_WORDS
    if not req:
        return True
    il = instr.lower()
    return any(w in il for w in req)


def control_key(row: dict[str, Any]) -> str:
    m = row.get("meta") or {}
    anc = " > ".join((m.get("ancestors") or [])[-2:])
    parts = [
        str(row.get("app") or ""),
        str(m.get("role") or ""),
        str(m.get("name") or ""),
        str(m.get("desc") or "")[:80],
        anc[:80],
        "tb" if m.get("in_toolbar") else "",
    ]
    return "\t".join(parts)


def clean_instruction(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    s = " ".join(text.strip().strip('"').strip("'").split())
    if not (10 <= len(s) <= 220):
        return None
    if BAD_PHRASES.search(s):
        return None
    if not any(ch.isalpha() for ch in s):
        return None
    return s


def parse_llm_json(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    # Strip any accidental <think>...</think> block if a reasoning model emits one
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("skip") is True:
        return {"skip": True, "functional": None, "intent": None}
    func = clean_instruction(obj.get("functional"))
    intent = clean_instruction(obj.get("intent"))
    if not func and not intent:
        return None
    return {"skip": False, "functional": func, "intent": intent}


def build_user_prompt(row: dict[str, Any]) -> str:
    m = row.get("meta") or {}
    app_name = APP_FRIENDLY.get(row.get("app", ""), row.get("app", "Desktop app"))
    lines = [
        f"App: {app_name}",
        f"Window: {m.get('window_title') or app_name}",
        f"Role: {m.get('role') or m.get('kind') or 'control'}",
        f"Name: {m.get('name') or ''}",
    ]
    if m.get("desc"):
        lines.append(f"Tooltip/Description: {m['desc']}")
    if m.get("ancestors"):
        lines.append(f"Container path: {' > '.join(m['ancestors'])}")
    if m.get("in_toolbar"):
        lines.append("Location: application toolbar (likely an icon button)")
    elif m.get("is_icon"):
        lines.append("Appearance: compact icon button")
    lines.append("Output JSON:")
    return "\n".join(lines)


def query_llm(
    server: str,
    user_prompt: str,
    model: str = "local",
    temp: float = 0.35,
    timeout: int = 120,
) -> dict[str, Any] | None:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temp,
        "top_p": 0.9,
        "max_tokens": 110,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget": 0,
    }
    req = urllib.request.Request(
        server.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return parse_llm_json(content)


def make_spatial_instruction(meta: dict[str, Any], rng: random.Random) -> str | None:
    sp = meta.get("spatial")
    if not isinstance(sp, dict):
        return None
    landmark = str(sp.get("landmark") or "").strip()
    rel = str(sp.get("relation") or "").strip()
    lkind = str(sp.get("landmark_kind") or "control").strip()
    if not landmark or not rel:
        return None
    tkind = "toolbar button" if meta.get("in_toolbar") else ("icon" if meta.get("is_icon") else str(meta.get("kind") or "button"))
    return rng.choice(SPATIAL_TEMPLATES).format(tkind=tkind, rel=rel, landmark=landmark, lkind=lkind)


def crop_with_landmark(
    full_bbox: list[float],
    landmark_px: list[float] | None,
    w: int,
    h: int,
    crop_w: int,
    rng: random.Random,
) -> tuple[list[int], list[float]] | None:
    """Cascade crop containing the target, and (if given) also the spatial landmark."""
    import groundcua_it as GI

    if landmark_px is None:
        return GI.crop_view(full_bbox, w, h, crop_w, rng)
    tx0, ty0, tx1, ty1 = full_bbox[0] * w, full_bbox[1] * h, full_bbox[2] * w, full_bbox[3] * h
    lx0, ly0, lx1, ly1 = landmark_px
    ux0, uy0, ux1, uy1 = min(tx0, lx0), min(ty0, ly0), max(tx1, lx1), max(ty1, ly1)
    cw, ch = min(w, crop_w), min(h, int(crop_w * GI.CROP_ASPECT))
    lo_x = max(0, int(ux1 - cw) + 1)
    hi_x = min(w - cw, int(ux0))
    lo_y = max(0, int(uy1 - ch) + 1)
    hi_y = min(h - ch, int(uy0))
    if lo_x > hi_x or lo_y > hi_y:
        return None
    vx, vy = rng.randint(lo_x, hi_x), rng.randint(lo_y, hi_y)
    nb = GI.norm_box([tx0 - vx, ty0 - vy, tx1 - vx, ty1 - vy], cw, ch)
    return ([vx, vy, vx + cw, vy + ch], nb) if nb else None


def main(argv: list[str] | None = None) -> int:
    import groundcua_it as GI

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=pathlib.Path, required=True, help="train.jsonl from build_rows.py --emit-meta")
    ap.add_argument("--eval-dir", type=pathlib.Path, required=True, help="benchmarks dir for strict text decontamination")
    ap.add_argument("--server", required=True, help="OpenAI-compatible local LLM endpoint (e.g. http://127.0.0.1:18105/v1)")
    ap.add_argument("--model", default="local")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="output rewritten hard train.jsonl")
    ap.add_argument("--cache", type=pathlib.Path, default=None, help="resumable per-control rewrite cache jsonl")
    ap.add_argument("--workers", type=int, default=2, help="concurrent HTTP requests to llama-server")
    ap.add_argument("--crop-frac", type=float, default=0.45, help="fraction of non-spatial rows given 1024/512 cascade crops")
    ap.add_argument("--spatial-frac", type=float, default=0.22, help="target share of geometrically verified spatial rows")
    ap.add_argument("--expand-spatial", action="store_true",
                    help="also emit a verified spatial row alongside functional/intent for eligible controls")
    ap.add_argument("--direct-frac", type=float, default=0.12, help="keep small share of crisp direct template rows")
    ap.add_argument("--max-per-control", type=int, default=4, help="cap rows per unique control")
    ap.add_argument("--max-app-share", type=float, default=0.22, help="cap any single app's share (0 = no cap)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    if is_eval_path(a.rows):
        raise SystemExit(f"Refusing to rewrite EVAL_ONLY rows: {a.rows}")

    raw_rows = [json.loads(line) for line in a.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_rows:
        raise SystemExit(f"No rows in {a.rows}")

    _, eval_texts = BR.all_eval_refs(a.eval_dir)

    cache_path = a.cache or a.out.with_name(a.out.stem + ".rewrites.jsonl")
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["key"]] = rec["result"]

    # Collect unique control signatures needing LLM rewrites (handle cells/files/calc keys deterministically)
    unique_controls: dict[str, dict[str, Any]] = {}
    det_count = 0
    for r in raw_rows:
        if BR.held_out(r.get("app", "")):
            continue
        m = r.get("meta") or {}
        name_l = str(m.get("name") or "").strip().lower()
        if not name_l or name_l in SKIP_EXACT_NAMES:
            continue
        k = control_key(r)
        if k in unique_controls:
            continue
        unique_controls[k] = r
        if k not in cache:
            det = deterministic_rewrite(r)
            if det is not None:
                cache[k] = det
                det_count += 1

    todo = [(k, build_user_prompt(r)) for k, r in unique_controls.items() if k not in cache]
    print(f"[rewrite] total_rows={len(raw_rows)} unique_controls={len(unique_controls)} "
          f"deterministic={det_count} cached={len(cache) - det_count} todo={len(todo)}",
          flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    done_now = 0
    failed = 0

    def _run_one(item: tuple[str, str]) -> tuple[str, dict[str, Any] | None]:
        k, prompt = item
        for attempt in range(2):
            try:
                res = query_llm(a.server, prompt, model=a.model, temp=0.35 + 0.15 * attempt)
                if res is not None:
                    return k, res
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        return k, None

    if todo:
        with cache_path.open("a", encoding="utf-8") as cfh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
                for k, res in ex.map(_run_one, todo):
                    if res is not None:
                        cache[k] = res
                        cfh.write(json.dumps({"key": k, "result": res}, ensure_ascii=False) + "\n")
                        cfh.flush()
                    else:
                        failed += 1
                    done_now += 1
                    if done_now % 50 == 0 or done_now == len(todo):
                        rate = done_now / max(0.01, time.monotonic() - t0)
                        print(f"[rewrite] {done_now}/{len(todo)} ok={done_now - failed} fail={failed} ({rate:.2f} ctrl/s)",
                              flush=True)

    rng = random.Random(a.seed)
    rng.shuffle(raw_rows)

    out_rows: list[dict[str, Any]] = []
    by_ctrl: collections.Counter[str] = collections.Counter()
    stats: collections.Counter[str] = collections.Counter()

    for r in raw_rows:
        app = str(r.get("app") or "")
        if BR.held_out(app):
            stats["dropped_held_out"] += 1
            continue
        m = r.get("meta") or {}
        name_l = str(m.get("name") or "").strip().lower()
        if not name_l or name_l in SKIP_EXACT_NAMES:
            stats["dropped_trivial_name"] += 1
            continue
        k = control_key(r)
        if by_ctrl[k] >= a.max_per_control:
            stats["dropped_per_control"] += 1
            continue

        rw = cache.get(k)
        if rw and rw.get("skip"):
            stats["dropped_llm_skip"] += 1
            continue

        # Choose style: functional / intent / spatial / direct
        ctrl_name = str(m.get("name") or "")
        candidates_text: list[tuple[str, str]] = []
        if rw:
            if rw.get("functional") and passes_specificity(rw["functional"], ctrl_name):
                candidates_text.append(("gnome-functional" + ("-icon" if m.get("is_icon") else ""), rw["functional"]))
            if rw.get("intent") and passes_specificity(rw["intent"], ctrl_name):
                candidates_text.append(("gnome-intent" + ("-icon" if m.get("is_icon") else ""), rw["intent"]))

        sp_text = make_spatial_instruction(m, rng)
        use_spatial = sp_text is not None and (rng.random() < a.spatial_frac or not candidates_text)

        if use_spatial and sp_text:
            style, instr = ("gnome-spatial", sp_text)
        elif candidates_text and rng.random() >= a.direct_frac:
            # Cycle across functional and intent phrasings for repeated sightings of the same control
            style, instr = candidates_text[by_ctrl[k] % len(candidates_text)]
        elif candidates_text:
            style, instr = ("gnome-direct", r["instruction"])
        else:
            stats["dropped_no_rewrite"] += 1
            continue

        if norm_text(instr) in eval_texts:
            stats["dropped_eval_text"] += 1
            continue

        full_bbox = m.get("full_bbox") or r["bbox"]
        sw, sh = m.get("screen_size") or [1920, 1080]
        view = None
        bbox = list(full_bbox)
        if style == "gnome-spatial":
            # Keep spatial rows full-screen or in a 1024px crop that explicitly includes BOTH target & landmark
            if rng.random() < 0.3:
                lm_box = (m.get("spatial") or {}).get("landmark_bbox")
                cv = crop_with_landmark(full_bbox, lm_box, sw, sh, 1024, rng)
                if cv:
                    view, bbox = cv
        elif rng.random() < a.crop_frac:
            cv = GI.crop_view(full_bbox, sw, sh, rng.choice(GI.CROP_WIDTHS), rng)
            if cv:
                view, bbox = cv

        out_rows.append({
            "image": r["image"],
            "instruction": instr,
            "bbox": [round(v, 5) for v in bbox],
            "view": view,
            "kind": style,
            "app": app,
        })
        by_ctrl[k] += 1
        stats[f"style_{style}"] += 1

        if (
            a.expand_spatial
            and style != "gnome-spatial"
            and sp_text
            and by_ctrl[k] < a.max_per_control
            and norm_text(sp_text) not in eval_texts
            and rng.random() < 0.55
        ):
            sp_view = None
            sp_bbox = list(full_bbox)
            if rng.random() < 0.35:
                lm_box = (m.get("spatial") or {}).get("landmark_bbox")
                cv = crop_with_landmark(full_bbox, lm_box, sw, sh, 1024, rng)
                if cv:
                    sp_view, sp_bbox = cv
            out_rows.append({
                "image": r["image"],
                "instruction": sp_text,
                "bbox": [round(v, 5) for v in sp_bbox],
                "view": sp_view,
                "kind": "gnome-spatial",
                "app": app,
            })
            by_ctrl[k] += 1
            stats["style_gnome-spatial"] += 1

    # Optional per-app balance cap so one app (e.g. calc or gnome-shell) doesn't dominate
    if a.max_app_share > 0 and out_rows:
        rng.shuffle(out_rows)
        cap = max(100, int(len(out_rows) * a.max_app_share))
        app_counts: collections.Counter[str] = collections.Counter()
        balanced = []
        for row in out_rows:
            if app_counts[row["app"]] < cap:
                balanced.append(row)
                app_counts[row["app"]] += 1
            else:
                stats["dropped_app_cap"] += 1
        out_rows = balanced

    rng.shuffle(out_rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    summary = {
        "rows": len(out_rows),
        "crops": sum(r["view"] is not None for r in out_rows),
        "by_app": dict(collections.Counter(r["app"] for r in out_rows)),
        "by_kind": dict(collections.Counter(r["kind"] for r in out_rows)),
        "stats": dict(stats),
        "minutes": round((time.monotonic() - t0) / 60.0, 2),
    }
    a.out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)
    return 0 if out_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
