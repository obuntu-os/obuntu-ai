#!/usr/bin/env python3
"""Generate 100% synthetic, strictly decontaminated training data for Obuntu-Cortex-4B.

Obuntu-Cortex is the local executive model in Obuntu Pilot v2 ("Cortex + Specialist Mesh").
It reads spatially grouped AT-SPI2 + OCR elements, structured TaskMemory (`subgoals`, `facts`,
`failed_attempts`), a concise visual summary, and step history, then outputs a brief `<think>`
plan followed by ONE valid Pilot v2 JSON action (`click`, `double_click`, `right_click`,
`type`, `key`, `scroll`, `drag`, `sequence`, `run_in_terminal`, `wait`, `done`, `fail`).

Strict hygiene rules:
- 100% synthetic templates + procedural Linux desktop scenarios (zero OSWorld/EVAL_ONLY data).
- Zero personal/real-host paths, zero real emails/domains, zero confidential strings.
- Optional `--decontam-jsonl` / `--decontam-dir` filter drops any generated example whose
  normalized goal or 8-gram overlaps any evaluation set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import shlex
from typing import Any

# Kept byte-compatible with tools/bench/osworld/dual_pilot.py PLANNER_SYSTEM
CORTEX_SYSTEM = """You are Obuntu Cortex, an expert local Linux desktop executive agent operating an Ubuntu GNOME computer via mouse and keyboard.

You receive:
- GOAL: the user's exact task.
- TASK MEMORY: your own structured checklist (`subgoals`), discovered `facts` (paths/outputs/values), and `failed_attempts` blacklist.
- VISUAL SUMMARY: a concise visual read of the current screen (active app, dialogs, unsaved `*`, terminal stdout/EXIT code).
- ELEMENTS: spatially grouped interactive UI controls from AT-SPI2 (`e1..`) and local CPU OCR (`o1..`).

Return ONLY ONE valid JSON object for the single next action (always keep `subgoals` and `facts` updated when they change):
- {"action":"click","element_id":"e4","say":"...","subgoals":["[DONE] ...","[ACTIVE] ..."],"facts":{...}}
- {"action":"click","target":"precise visual description of UI control","say":"..."}
- {"action":"double_click","element_id":"e4"|"target":"...","say":"..."}
- {"action":"right_click","element_id":"e4"|"target":"...","say":"..."}
- {"action":"type","text":"exact text","element_id":"e4"|"target":"..." (optional),"clear":false,"submit":true,"say":"..."}
- {"action":"key","keys":"ctrl+s","repeat":1,"say":"..."}
- {"action":"scroll","direction":"down"|"up"|"left"|"right","amount":5,"target":"optional","say":"..."}
- {"action":"drag","from":"visual start","to":"visual end","say":"..."}
- {"action":"sequence","steps":[<2 to 3 simple actions: key/type/click/double_click/wait>],"say":"..."}
- {"action":"run_in_terminal","cmd":"bash or python3 command","open_new":false,"say":"..."}
  (Runs cleanly via GNOME Terminal keystrokes — set "open_new":true if no terminal is focused yet! Ideal for OS/gsettings/dconf, file ops, CSV/XLSX/DOCX/PPTX/JSON/code edits, git, or verifying files exist before `done`. Output & EXIT code appear on screen next turn.)
- {"action":"wait","say":"waiting for load"}  (NEVER twice in a row)
- {"action":"done","say":"verified summary","subgoals":["[DONE] ..."]}
- {"action":"fail","say":"strictly impossible reason"}

High-scoring Ubuntu GNOME strategy:
1. Choose the cleanest modality: use `run_in_terminal` (`open_new:true` first time) for OS configs, file search/edits, VSCode settings/code, spreadsheet/document scripting (or inspecting files before/after GUI edits); use `element_id` / visual `target` / `sequence` for browser, GIMP, VLC, Thunderbird, or GUI-only state.
2. If an app (LibreOffice, VSCode, GIMP, etc.) already has a file open and you modify that file via terminal, either save/close the app first or reload it so the open GUI doesn't overwrite your changes!
3. Desktop and file-manager icons require `double_click`, never single `click`.
4. NEVER repeat anything listed in FAILED ATTEMPTS. Switch strategy immediately.
5. Before returning `done`, verify every requirement is actually saved on disk (`ctrl+s` or terminal check) and mark all `subgoals` as `[DONE]`."""

VALID_ACTIONS = frozenset({
    "click", "double_click", "right_click", "type", "key", "scroll",
    "drag", "sequence", "run_in_terminal", "wait", "done", "fail",
})

# Synthetic safe pools (100% fictional, generic Ubuntu user `user`)
DIRS = ["Documents", "Desktop", "Downloads", "Projects", "Reports", "Workspace", "Backups", "Data"]
PROJECTS = ["atlas", "beacon", "cedar", "delta", "ember", "falcon", "granite", "harbor", "iris", "juniper", "kestrel", "lumen"]
FILES_TXT = ["notes.txt", "summary.txt", "changelog.md", "todo.md", "readme.txt", "draft.md", "meeting.txt", "spec.txt"]
FILES_CSV = ["sales.csv", "expenses.csv", "metrics.csv", "inventory.csv", "roster.csv", "orders.csv", "scores.csv", "budget.csv"]
FILES_XLSX = ["quarterly_budget.xlsx", "team_hours.xlsx", "product_catalog.xlsx", "gradebook.xlsx", "travel_log.xlsx", "revenue_2026.xlsx"]
FILES_IMG = ["banner.png", "photo_01.jpg", "diagram.png", "poster.png", "thumbnail.jpg", "hero.png"]
FILES_MEDIA = ["clip_01.mp4", "lecture.mkv", "podcast.wav", "intro.mp3", "demo_vid.mp4"]
FILES_DOC = ["proposal.docx", "handbook.docx", "slides_q3.pptx", "pitch_deck.pptx", "report_final.pdf"]
MOCK_SITES = [
    ("http://shop.local:8080", "LocalShop"),
    ("http://mail.local:8081", "MailBox"),
    ("http://wiki.local:8082", "TeamWiki"),
    ("http://board.local:8083", "TaskBoard"),
    ("http://docs.local:8084", "DocHub"),
    ("http://analytics.local:8085", "MetricView"),
]
EMAILS = [
    "alex@example.test", "sam@example.test", "morgan@example.test",
    "taylor@example.test", "casey@example.test", "riley@example.test",
]
GSETTINGS_ITEMS = [
    ("enable dark mode", "org.gnome.desktop.interface color-scheme", "'prefer-dark'"),
    ("switch to light theme", "org.gnome.desktop.interface color-scheme", "'default'"),
    ("show battery percentage in the top bar", "org.gnome.desktop.interface show-battery-percentage", "true"),
    ("use 24-hour clock format", "org.gnome.desktop.interface clock-format", "'24h'"),
    ("show seconds in the top bar clock", "org.gnome.desktop.interface clock-show-seconds", "true"),
    ("set screen blank timeout to 10 minutes", "org.gnome.desktop.session idle-delay", "600"),
    ("disable mouse natural scrolling", "org.gnome.desktop.peripherals.mouse natural-scroll", "false"),
    ("enable night light", "org.gnome.settings-daemon.plugins.color night-light-enabled", "true"),
    ("set dock icon size to 36", "org.gnome.shell.extensions.dash-to-dock dash-max-icon-size", "36"),
    ("auto-hide the dock", "org.gnome.shell.extensions.dash-to-dock dock-fixed", "false"),
]
VSCODE_SETTINGS = [
    ("set editor tab size to 2 spaces", "editor.tabSize", 2),
    ("set editor tab size to 4 spaces", "editor.tabSize", 4),
    ("enable word wrap in VS Code", "editor.wordWrap", "on"),
    ("enable format on save in VS Code", "editor.formatOnSave", True),
    ("hide the minimap in VS Code", "editor.minimap.enabled", False),
    ("set editor font size to 16", "editor.fontSize", 16),
    ("enable auto save after delay", "files.autoSave", "afterDelay"),
    ("trim trailing whitespace on save", "files.trimTrailingWhitespace", True),
    ("insert final newline on save", "files.insertFinalNewline", True),
]
CHROME_EXTS = ["Dark Reader", "JSON Formatter", "uBlock Lite", "React DevTools", "Markdown Viewer"]
APP_SHORTCUTS: dict[str, list[tuple[str, str | list[dict[str, Any]], str]]] = {
    "Firefox": [
        ("open a new browser tab", "ctrl+t", "Open new tab"),
        ("focus the browser address bar", "ctrl+l", "Focus address bar"),
        ("close the active tab", "ctrl+w", "Close current tab"),
        ("zoom in on the page", "ctrl+plus", "Zoom in"),
        ("reload the current page", "ctrl+r", "Reload page"),
    ],
    "LibreOffice Writer": [
        ("save the current document", "ctrl+s", "Save document"),
        ("open Find and Replace", "ctrl+h", "Open Find and Replace"),
        ("select all text and copy it", [{"action": "key", "keys": "ctrl+a"}, {"action": "key", "keys": "ctrl+c"}], "Select all text and copy it"),
        ("undo the previous edit", "ctrl+z", "Undo last edit"),
        ("open the file save-as dialog", "ctrl+shift+s", "Open Save As"),
    ],
    "Text Editor": [
        ("save the current document", "ctrl+s", "Save document"),
        ("open Find and Replace", "ctrl+h", "Open Find and Replace"),
        ("select all text and copy it", [{"action": "key", "keys": "ctrl+a"}, {"action": "key", "keys": "ctrl+c"}], "Select all text and copy it"),
        ("undo the previous edit", "ctrl+z", "Undo last edit"),
        ("open the file save-as dialog", "ctrl+shift+s", "Open Save As"),
    ],
    "VS Code": [
        ("save the current file", "ctrl+s", "Save file"),
        ("open Find and Replace", "ctrl+h", "Open Find and Replace"),
        ("select all text and copy it", [{"action": "key", "keys": "ctrl+a"}, {"action": "key", "keys": "ctrl+c"}], "Select all text and copy it"),
        ("undo the previous edit", "ctrl+z", "Undo last edit"),
        ("open Quick Open file search", "ctrl+p", "Open Quick Open"),
        ("open the Command Palette", "ctrl+shift+p", "Open Command Palette"),
    ],
    "VLC Media Player": [
        ("toggle playback pause", "space", "Toggle play/pause"),
        ("mute or unmute audio", "m", "Toggle mute"),
        ("toggle fullscreen playback", "f", "Toggle fullscreen"),
        ("open VLC Preferences", "ctrl+p", "Open VLC Preferences"),
    ],
    "GIMP": [
        ("save the current XCF image", "ctrl+s", "Save GIMP project"),
        ("open the Export As dialog", "ctrl+shift+e", "Open Export As"),
        ("undo the previous edit", "ctrl+z", "Undo last edit"),
        ("open the file save-as dialog", "ctrl+shift+s", "Open Save As"),
    ],
}


def _py_cmd(code: str) -> str:
    """Wrap a valid Python one-liner in a shell-safe `python3 -c ...` command."""
    return f"python3 -c {shlex.quote(code)}"


def _fmt_user_prompt(
    goal: str,
    step: int,
    subgoals: list[str] | None,
    facts: dict[str, str] | None,
    failed: list[str] | None,
    visual_summary: str,
    history: list[str],
    screen_zones: dict[str, list[str]],
) -> str:
    mem_lines = ["TASK MEMORY:"]
    if subgoals:
        mem_lines.append("  SUBGOALS:\n" + "\n".join(f"    - {s}" for s in subgoals))
    if facts:
        mem_lines.append("  FACTS:\n" + "\n".join(f"    - {k}: {v}" for k, v in facts.items()))
    if failed:
        mem_lines.append("  FAILED ATTEMPTS (DO NOT REPEAT):\n" + "\n".join(f"    - {x}" for x in failed))
    if len(mem_lines) == 1:
        mem_lines.append("  (none yet — establish concise subgoals on step 1)")
    mem = "\n".join(mem_lines)

    hist = "\n".join(history[-12:]) if history else "(none yet)"
    vsum = f"VISUAL SUMMARY: {visual_summary}\n" if visual_summary else ""
    zone_chunks = []
    for z in ("TOP BAR", "LEFT SIDEBAR", "MAIN AREA", "BOTTOM BAR"):
        items = screen_zones.get(z) or []
        if items:
            zone_chunks.append(f"=== {z} ===\n" + "\n".join(items))
    spatial = "\n".join(zone_chunks) if zone_chunks else "(no elements detected)"
    return (
        f"GOAL: {goal}\n\n"
        f"STEP: {step}\n"
        f"{mem}\n"
        f"{vsum}\n"
        f"HISTORY:\n{hist}\n\n"
        f"<screen untrusted>\n{spatial}\n</screen>\n\n"
        "Return ONE JSON object for the single next action."
    )


def _fmt_assistant(think: str, action_obj: dict[str, Any]) -> str:
    t = " ".join(think.split()).strip()
    return f"<think>\n{t}\n</think>\n{json.dumps(action_obj, ensure_ascii=False, separators=(',', ':'))}"


def _make_sample(category: str, goal: str, user_prompt: str, think: str, action_obj: dict[str, Any]) -> dict[str, Any]:
    assert action_obj.get("action") in VALID_ACTIONS, f"Invalid action: {action_obj}"
    return {
        "category": category,
        "goal": goal,
        "messages": [
            {"role": "system", "content": CORTEX_SYSTEM},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": _fmt_assistant(think, action_obj)},
        ],
    }


def _desktop_base_zones(rng: random.Random, extra_main: list[str] | None = None) -> dict[str, list[str]]:
    return {
        "TOP BAR": [
            "e1 button 'Activities' @ (42,14)",
            "e2 label 'Sat 10:24' @ (960,14)",
            "e3 button 'System Menu' @ (1870,14)",
        ],
        "LEFT SIDEBAR": [
            "e4 button 'Files' @ (32,120)",
            "e5 button 'Firefox' @ (32,190)",
            "e6 button 'Terminal' @ (32,260)",
            "e7 button 'LibreOffice Calc' @ (32,330)",
            "e8 button 'VS Code' @ (32,400)",
        ],
        "MAIN AREA": extra_main if extra_main is not None else [
            f"o1 text '{rng.choice(FILES_DOC)}' @ (140,140)",
            f"o2 text '{rng.choice(FILES_XLSX)}' @ (140,240)",
        ],
    }


def _gen_os_terminal_episode(rng: random.Random, split: str) -> list[dict[str, Any]]:
    """Generate 2-3 step Linux OS/file/CLI episodes using `run_in_terminal` + verification."""
    out: list[dict[str, Any]] = []
    kind = rng.choice([
        "archive", "gsettings", "csv_filter", "json_edit", "find_move",
        "symlink_chmod", "ffmpeg_convert", "discover_file_then_edit",
        "dconf_discover_and_set", "offline_ini_config",
    ])
    d = rng.choice(DIRS)
    proj = rng.choice(PROJECTS)
    if split == "dev":
        proj = f"dev_{proj}"

    if kind == "archive":
        src_dir = f"~/{d}/{proj}"
        dst_tgz = f"~/Backups/{proj}_backup.tar.gz"
        goal = f"Create a gzipped tar archive of {src_dir} and save it to {dst_tgz}."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            "Ubuntu GNOME desktop is visible with no terminal open.",
            [], _desktop_base_zones(rng),
        )
        sg1 = [f"[ACTIVE] Archive {src_dir} to {dst_tgz} via terminal", "[TODO] Verify archive contents and exit code"]
        a1 = {
            "action": "run_in_terminal",
            "cmd": f"mkdir -p ~/Backups && tar -czf {dst_tgz} -C ~/{d} {proj} && tar -tzf {dst_tgz} | head -n 10",
            "open_new": True,
            "say": f"Open terminal and create {dst_tgz}",
            "subgoals": sg1,
            "facts": {"src": src_dir, "archive": dst_tgz},
        }
        out.append(_make_sample("os_terminal", goal, u1, f"Archiving a directory is fastest and most reliable in terminal. Open a terminal, create {dst_tgz}, and list its entries to verify.", a1))

        u2 = _fmt_user_prompt(
            goal, 2, sg1, {"src": src_dir, "archive": dst_tgz}, None,
            f"GNOME Terminal is focused showing `{proj}/readme.txt`, `{proj}/data.csv`, and `EXIT=0`.",
            ["Step 1: run_in_terminal (open_new=true)", "Verify: screen changed (18.4% pixels)."],
            {"TOP BAR": ["e1 button 'Activities' @ (42,14)"], "MAIN AREA": [f"o1 text '{proj}/readme.txt' @ (340,260)", "o2 text 'EXIT=0' @ (220,340)"]},
        )
        a2 = {
            "action": "done",
            "say": f"Created and verified {dst_tgz} (EXIT=0).",
            "subgoals": [f"[DONE] Archive {src_dir} to {dst_tgz} via terminal", "[DONE] Verify archive contents and exit code"],
        }
        out.append(_make_sample("os_terminal", goal, u2, "Terminal shows the archive entries and EXIT=0, so every requirement is verified.", a2))

    elif kind == "gsettings":
        desc, key, val = rng.choice(GSETTINGS_ITEMS)
        goal = f"Configure Ubuntu GNOME to {desc}."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            "Ubuntu GNOME desktop is visible.", [], _desktop_base_zones(rng),
        )
        sg1 = [f"[ACTIVE] Set {key} to {val}", "[TODO] Verify setting value"]
        a1 = {
            "action": "run_in_terminal",
            "cmd": f"gsettings set {key} {val} && gsettings get {key}",
            "open_new": True,
            "say": f"Apply GNOME setting {key}={val}",
            "subgoals": sg1,
            "facts": {"gsettings_key": key, "target_value": val},
        }
        out.append(_make_sample("os_terminal", goal, u1, f"GNOME desktop preferences can be set and verified cleanly with gsettings via terminal.", a1))

        u2 = _fmt_user_prompt(
            goal, 2, sg1, {"gsettings_key": key, "target_value": val}, None,
            f"GNOME Terminal shows `{val}` followed by `EXIT=0`.",
            ["Step 1: run_in_terminal", "Verify: screen changed (16.1% pixels)."],
            {"MAIN AREA": [f"o1 text '{val}' @ (240,220)", "o2 text 'EXIT=0' @ (240,260)"]},
        )
        a2 = {
            "action": "done",
            "say": f"Updated {key} to {val} and verified with gsettings get.",
            "subgoals": [f"[DONE] Set {key} to {val}", "[DONE] Verify setting value"],
        }
        out.append(_make_sample("os_terminal", goal, u2, f"gsettings get printed {val} with EXIT=0, confirming the setting persisted.", a2))

    elif kind == "csv_filter":
        fn = f"{proj}_{rng.choice(FILES_CSV)}"
        col = rng.choice(["status", "region", "department", "tier"])
        keep = rng.choice(["approved", "active", "north", "core"])
        out_fn = fn.replace(".csv", f"_{keep}.csv")
        goal = f"Filter ~/{d}/{fn} to keep only rows where {col} equals '{keep}' and save the result to ~/{d}/{out_fn}."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            "Ubuntu desktop showing Files window in the background.", [], _desktop_base_zones(rng),
        )
        src_p = f"~/{d}/{fn}"
        dst_p = f"~/{d}/{out_fn}"
        py = _py_cmd(
            f"import csv, os; p = os.path.expanduser({src_p!r}); q = os.path.expanduser({dst_p!r}); "
            f"r = list(csv.DictReader(open(p, newline=''))); "
            f"keep = [x for x in r if x.get({col!r}, '').strip().lower() == {keep!r}]; "
            f"w = csv.DictWriter(open(q, 'w', newline=''), fieldnames=r[0].keys()); "
            f"w.writeheader(); w.writerows(keep); print('KEPT', len(keep), 'OF', len(r))"
        )
        sg1 = [f"[ACTIVE] Filter {fn} by {col}=={keep} into {out_fn}", "[TODO] Confirm row count and EXIT=0"]
        a1 = {
            "action": "run_in_terminal",
            "cmd": py,
            "open_new": True,
            "say": f"Filter {fn} with Python csv module",
            "subgoals": sg1,
            "facts": {"input": src_p, "output": dst_p},
        }
        out.append(_make_sample("os_terminal", goal, u1, "CSV filtering is exact and fast with Python's csv module in terminal, preserving headers cleanly.", a1))

        u2 = _fmt_user_prompt(
            goal, 2, sg1, {"input": src_p, "output": dst_p}, None,
            "GNOME Terminal shows `KEPT 14 OF 52` and `EXIT=0`.",
            ["Step 1: run_in_terminal", "Verify: screen changed (19.0% pixels)."],
            {"MAIN AREA": ["o1 text 'KEPT 14 OF 52' @ (260,240)", "o2 text 'EXIT=0' @ (260,280)"]},
        )
        a2 = {
            "action": "done",
            "say": f"Saved 14 matching rows to {dst_p} (EXIT=0).",
            "subgoals": [f"[DONE] Filter {fn} by {col}=={keep} into {out_fn}", "[DONE] Confirm row count and EXIT=0"],
        }
        out.append(_make_sample("os_terminal", goal, u2, "Python printed KEPT 14 OF 52 with EXIT=0, verifying the filtered CSV was written.", a2))

    elif kind == "json_edit":
        key = rng.choice(["port", "log_level", "max_workers", "theme", "timeout_sec"])
        val_map: dict[str, Any] = {
            "port": rng.choice([8080, 9090, 9443]),
            "log_level": rng.choice(["info", "debug", "warn"]),
            "max_workers": rng.choice([2, 4, 8]),
            "theme": rng.choice(["slate", "nord", "carbon"]),
            "timeout_sec": rng.choice([30, 45, 60]),
        }
        val = val_map[key]
        cfg = f"~/{d}/{proj}/config.json"
        goal = f"Update {cfg} so that `{key}` is set to {json.dumps(val)}, keeping all other keys intact."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = _py_cmd(
            f"import json, os; p = os.path.expanduser({cfg!r}); "
            f"d = json.load(open(p)); d[{key!r}] = {val!r}; "
            f"json.dump(d, open(p, 'w'), indent=2); print(d[{key!r}])"
        )
        sg1 = [f"[ACTIVE] Update {key} in {cfg}", "[TODO] Verify updated JSON"]
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Set {key}={json.dumps(val)} in {cfg}", "subgoals": sg1, "facts": {"config": cfg},
        }
        out.append(_make_sample("os_terminal", goal, u1, "Editing JSON with Python preserves valid syntax and all other keys.", a1))

    elif kind == "find_move":
        ext = rng.choice(["log", "tmp", "bak", "csv", "png"])
        goal = f"Move all *.{ext} files from ~/Downloads into ~/{d}/{proj}_archive/."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Files app open at Downloads.", [], _desktop_base_zones(rng))
        cmd = f"mkdir -p ~/{d}/{proj}_archive && find ~/Downloads -maxdepth 1 -type f -name '*.{ext}' -exec mv -t ~/{d}/{proj}_archive {{}} + && ls -la ~/{d}/{proj}_archive"
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Move *.{ext} files into ~/{d}/{proj}_archive",
            "subgoals": [f"[ACTIVE] Move *.{ext} files to ~/{d}/{proj}_archive", "[TODO] Confirm moved files"],
        }
        out.append(_make_sample("os_terminal", goal, u1, "Batch moving files by extension is instant and exact with find/mv in terminal.", a1))

    elif kind == "symlink_chmod":
        script = f"~/{d}/{proj}/run.sh"
        link = f"~/bin/{proj}-run"
        goal = f"Make {script} executable and create a symbolic link to it at {link}."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = f"mkdir -p ~/bin && chmod +x {script} && ln -sf {script} {link} && ls -la {link}"
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"chmod +x and symlink {script} -> {link}",
            "subgoals": ["[ACTIVE] chmod +x and create symlink", "[TODO] Verify symlink target"],
        }
        out.append(_make_sample("os_terminal", goal, u1, "Permissions and symlinks belong directly in terminal with chmod and ln -sf.", a1))

    elif kind == "discover_file_then_edit":
        fn = f"{proj}_{rng.choice(FILES_CSV)}"
        tag = rng.choice(["approved", "verified", "synced", "ready"])
        goal = f"Find the spreadsheet '{fn}' somewhere in the home directory and append a summary row with status '{tag}' using Python stdlib only."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Ubuntu GNOME desktop is visible; exact file path is unknown.", [], _desktop_base_zones(rng))
        sg1 = [f"[ACTIVE] Discover exact path of {fn} via find", f"[TODO] Append '{tag}' row using stdlib csv", "[TODO] Verify updated file"]
        a1 = {
            "action": "run_in_terminal",
            "cmd": f"find ~ -maxdepth 4 -type f -name {shlex.quote(fn)} 2>/dev/null",
            "open_new": True,
            "say": f"Discover exact path of {fn} before editing",
            "subgoals": sg1,
        }
        out.append(_make_sample("os_terminal", goal, u1, f"Never guess file paths. Run `find ~` first to locate the exact path of {fn}.", a1))

        real_path = f"~/{d}/{proj}/{fn}"
        u2 = _fmt_user_prompt(
            goal, 2, sg1, None, None,
            f"GNOME Terminal shows `/home/user/{d}/{proj}/{fn}` and `EXIT=0`.",
            ["Step 1: run_in_terminal find", "Verify: screen changed (14.2% pixels)."],
            {"MAIN AREA": [f"o1 text '/home/user/{d}/{proj}/{fn}' @ (320,240)", "o2 text 'EXIT=0' @ (220,280)"]},
        )
        cmd2 = _py_cmd(
            f"import csv, os; p = os.path.expanduser({real_path!r}); "
            f"rows = list(csv.reader(open(p, newline=''))); "
            f"cols = len(rows[0]) if rows else 2; "
            f"w = csv.writer(open(p, 'a', newline='')); "
            f"w.writerow(['summary'] + [{tag!r}] * max(1, cols - 1)); print('APPENDED', p)"
        )
        a2 = {
            "action": "run_in_terminal",
            "cmd": cmd2,
            "open_new": False,
            "say": f"Append '{tag}' summary row to {real_path} using stdlib csv",
            "subgoals": [f"[DONE] Discover exact path of {fn} via find", f"[ACTIVE] Append '{tag}' row using stdlib csv", "[TODO] Verify updated file"],
            "facts": {"file_path": real_path},
        }
        out.append(_make_sample("os_terminal", goal, u2, f"Terminal confirmed the exact path {real_path}. Edit it directly with Python stdlib `csv` (offline-safe, no pip install).", a2))

    elif kind == "dconf_discover_and_set":
        cols, rows_n = rng.choice([(100, 32), (120, 36), (132, 43), (140, 40)])
        prof_uuid = f"b1dcc9dd-5262-4d8d-a863-c897e6d9{rng.randint(1000, 9999)}"
        goal = f"Permanently set the default GNOME Terminal window size to {cols}x{rows_n} for project '{proj}'."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Ubuntu GNOME desktop is visible.", [], _desktop_base_zones(rng))
        sg1 = ["[ACTIVE] Discover default GNOME Terminal profile UUID via gsettings/dconf", f"[TODO] Set default-size-columns={cols} and default-size-rows={rows_n}", "[TODO] Verify with dconf dump"]
        a1 = {
            "action": "run_in_terminal",
            "cmd": "gsettings get org.gnome.Terminal.ProfilesList default && dconf dump /org/gnome/terminal/legacy/profiles:/",
            "open_new": True,
            "say": "Discover GNOME Terminal default profile UUID and existing dconf keys",
            "subgoals": sg1,
        }
        out.append(_make_sample("os_terminal", goal, u1, "Never guess GNOME Terminal profile paths. Query `gsettings get org.gnome.Terminal.ProfilesList default` and `dconf dump` first.", a1))

        u2 = _fmt_user_prompt(
            goal, 2, sg1, None, None,
            f"GNOME Terminal shows `'{prof_uuid}'` and profile `[:{prof_uuid}]`, `EXIT=0`.",
            ["Step 1: run_in_terminal discovered profile UUID", "Verify: screen changed (16.5% pixels)."],
            {"MAIN AREA": [f"o1 text '{prof_uuid}' @ (310,230)", "o2 text 'EXIT=0' @ (220,280)"]},
        )
        dpath = f"/org/gnome/terminal/legacy/profiles:/:{prof_uuid}/"
        a2 = {
            "action": "run_in_terminal",
            "cmd": f"dconf write {dpath}default-size-columns {cols} && dconf write {dpath}default-size-rows {rows_n} && dconf dump {dpath}",
            "open_new": False,
            "say": f"Write default-size-columns={cols} and default-size-rows={rows_n} via dconf",
            "subgoals": ["[DONE] Discover default GNOME Terminal profile UUID via gsettings/dconf", f"[ACTIVE] Set default-size-columns={cols} and default-size-rows={rows_n}", "[TODO] Verify with dconf dump"],
            "facts": {"profile_uuid": prof_uuid, "dconf_path": dpath},
        }
        out.append(_make_sample("os_terminal", goal, u2, f"Using the discovered UUID {prof_uuid}, write both keys via `dconf write` and dump the profile to verify.", a2))

    elif kind == "offline_ini_config":
        opt_key, opt_val, opt_desc = rng.choice([
            ("qt-bgcone", "0", "hide the VLC background cone icon"),
            ("play-and-exit", "1", "exit VLC automatically when playback ends"),
            ("metadata-network-access", "0", "disable VLC network metadata fetching"),
            ("loop", "1", "enable playlist loop in VLC"),
        ])
        goal = f"Configure VLC for workspace '{proj}' to {opt_desc} by updating its config file."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible with VLC closed.", [], _desktop_base_zones(rng))
        cmd = _py_cmd(
            "import os, pathlib, re; "
            "p = pathlib.Path(os.path.expanduser('~/.config/vlc/vlcrc')); "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            "s = p.read_text(encoding='utf-8') if p.exists() else ''; "
            f"pat = re.compile(r'^#?{opt_key}=.*$', re.M); "
            f"line = '{opt_key}={opt_val}'; "
            "s = pat.sub(line, s, count=1) if pat.search(s) else (s.rstrip() + '\\n' + line + '\\n'); "
            "p.write_text(s, encoding='utf-8'); print(line, '->', p)"
        )
        a1 = {
            "action": "run_in_terminal",
            "cmd": cmd,
            "open_new": True,
            "say": f"Set {opt_key}={opt_val} in ~/.config/vlc/vlcrc",
            "subgoals": [f"[ACTIVE] Update {opt_key}={opt_val} in ~/.config/vlc/vlcrc", "[TODO] Confirm EXIT=0"],
            "facts": {"vlc_config": "~/.config/vlc/vlcrc"},
        }
        out.append(_make_sample("os_terminal", goal, u1, "VLC stores preferences in `~/.config/vlc/vlcrc` (not gsettings). Update the exact key cleanly with Python stdlib.", a1))

    else:  # ffmpeg_convert
        src = f"{proj}_{rng.choice(FILES_MEDIA)}"
        dst = src.rsplit(".", 1)[0] + ".mp3"
        goal = f"Extract the audio track from ~/Videos/{src} and save it as ~/Music/{dst}."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = f"mkdir -p ~/Music && ffmpeg -y -i ~/Videos/{src} -vn -q:a 2 ~/Music/{dst} && ls -lh ~/Music/{dst}"
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Convert ~/Videos/{src} audio to ~/Music/{dst} via ffmpeg",
            "subgoals": [f"[ACTIVE] Extract audio to ~/Music/{dst}", "[TODO] Confirm output file size"],
        }
        out.append(_make_sample("os_terminal", goal, u1, "Audio extraction is exact and lossless-controlled via ffmpeg in terminal.", a1))

    return out


def _gen_office_episode(rng: random.Random, split: str) -> list[dict[str, Any]]:
    """Generate LibreOffice Calc/Writer/Impress + PDF workflows (both terminal-safe reload and GUI)."""
    out: list[dict[str, Any]] = []
    kind = rng.choice(["calc_openpyxl_close_first", "calc_gui_formula", "calc_gui_fill_down", "writer_pdf_export", "impress_pptx_python"])
    proj = rng.choice(PROJECTS)
    fn_xlsx = f"{proj}_{rng.choice(FILES_XLSX)}"
    fn_doc = f"{proj}_{rng.choice(FILES_DOC)}"
    d = rng.choice(["Desktop", "Documents", "Reports"])

    if kind == "calc_openpyxl_close_first":
        col_name = rng.choice(["Total", "Net", "Margin", "Delta"])
        wb_path = f"~/{d}/{fn_xlsx}"
        goal = f"In {wb_path} (currently open in LibreOffice Calc), add a '{col_name}' column in column E summing B:D for every data row and save the workbook."
        # Step 1: Close LibreOffice first so GUI doesn't clobber our file edit!
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            f"LibreOffice Calc is open showing `{fn_xlsx}` with columns A..D and 24 rows; no unsaved marker.",
            [],
            {
                "TOP BAR": ["e1 button 'File' @ (30,45)", "e2 button 'Edit' @ (75,45)", "e3 button 'Insert' @ (160,45)"],
                "MAIN AREA": ["o1 text 'Item' @ (120,210)", "o2 text 'Q1' @ (240,210)", "o3 text 'Q2' @ (340,210)", "o4 text 'Q3' @ (440,210)"],
            },
        )
        sg1 = [
            "[ACTIVE] Close LibreOffice Calc cleanly so file edits are not overwritten",
            f"[TODO] Add '{col_name}' SUM(B:D) formulas to {wb_path} via openpyxl",
            "[TODO] Verify saved workbook",
        ]
        a1 = {
            "action": "key",
            "keys": "ctrl+q",
            "say": "Close LibreOffice Calc before editing the file on disk",
            "subgoals": sg1,
            "facts": {"workbook": wb_path, "new_col": col_name},
        }
        out.append(_make_sample("office", goal, u1, f"{fn_xlsx} is currently open in LibreOffice Calc. Closing it cleanly first prevents the GUI from overwriting our openpyxl changes.", a1))

        # Step 2: Run openpyxl script in terminal
        u2 = _fmt_user_prompt(
            goal, 2, sg1, {"workbook": wb_path, "new_col": col_name}, None,
            "LibreOffice Calc closed; Ubuntu desktop is visible.",
            ["Step 1: key ctrl+q", "Verify: screen changed (82.3% pixels)."],
            _desktop_base_zones(rng),
        )
        sg2 = [
            "[DONE] Close LibreOffice Calc cleanly so file edits are not overwritten",
            f"[ACTIVE] Add '{col_name}' SUM(B:D) formulas to {wb_path} via openpyxl",
            "[TODO] Verify saved workbook",
        ]
        cmd = _py_cmd(
            f"import openpyxl, os; p = os.path.expanduser({wb_path!r}); "
            f"wb = openpyxl.load_workbook(p); ws = wb.active; ws['E1'] = {col_name!r}; "
            f"[ws.__setitem__(f'E{{r}}', f'=SUM(B{{r}}:D{{r}})') for r in range(2, ws.max_row + 1)]; "
            f"wb.save(p); print('ROWS', ws.max_row, 'E1', ws['E1'].value, 'E2', ws['E2'].value)"
        )
        a2 = {
            "action": "run_in_terminal",
            "cmd": cmd,
            "open_new": True,
            "say": f"Add {col_name} SUM formulas using openpyxl",
            "subgoals": sg2,
        }
        out.append(_make_sample("office", goal, u2, "Now that Calc is closed, edit the workbook cleanly with openpyxl and print sample cells to verify.", a2))

    elif kind == "calc_gui_formula":
        cell = rng.choice(["B12", "C15", "D10", "E8"])
        formula = rng.choice(["=SUM(B2:B11)", "=AVERAGE(C2:C14)", "=MAX(D2:D9)", "=MIN(E2:E7)"])
        goal = f"In the open LibreOffice Calc sheet, enter `{formula}` into cell {cell} and save the spreadsheet."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            f"LibreOffice Calc is open showing `{fn_xlsx}` with Name Box focused at `A1`.",
            [],
            {
                "TOP BAR": ["e1 entry 'Name Box' @ (65,130)", "e2 entry 'Input line' @ (480,130)", "e3 button 'Save' @ (52,88)"],
                "MAIN AREA": ["o1 text 'A1' @ (65,130)", "o2 text 'Total' @ (120,420)"],
            },
        )
        a1 = {
            "action": "sequence",
            "steps": [
                {"action": "type", "element_id": "e1", "text": cell, "clear": True, "submit": True},
                {"action": "type", "text": formula, "submit": True},
                {"action": "key", "keys": "ctrl+s"},
            ],
            "say": f"Jump to {cell} via Name Box, type {formula}, and save",
            "subgoals": [f"[ACTIVE] Enter {formula} in {cell} and save", "[TODO] Confirm saved (no unsaved marker)"],
        }
        out.append(_make_sample("office", goal, u1, f"Using the Name Box e1 lets us jump directly to {cell}, type {formula}, and save in one clean sequence.", a1))

    elif kind == "calc_gui_fill_down":
        rng_spec = rng.choice(["B1:E20", "B1:D30", "C2:F25", "A1:C15"])
        goal = f"In the open LibreOffice Calc sheet ({fn_xlsx}), fill down values across range {rng_spec} and save."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            f"LibreOffice Calc is open showing `{fn_xlsx}` with Name Box focused at `A1`.",
            [],
            {
                "TOP BAR": ["e1 entry 'Name Box' @ (65,130)", "e2 entry 'Input line' @ (480,130)", "e3 button 'Save' @ (52,88)"],
                "MAIN AREA": ["o1 text 'A1' @ (65,130)", "o2 text 'Header' @ (240,210)"],
            },
        )
        a1 = {
            "action": "sequence",
            "steps": [
                {"action": "type", "element_id": "e1", "text": rng_spec, "clear": True, "submit": True},
                {"action": "key", "keys": "ctrl+d"},
                {"action": "key", "keys": "ctrl+s"},
            ],
            "say": f"Select {rng_spec} via Name Box, Fill Down (Ctrl+D), and Save (Ctrl+S)",
            "subgoals": [f"[ACTIVE] Select {rng_spec} and Fill Down with Ctrl+D", "[TODO] Confirm saved"],
        }
        out.append(_make_sample("office", goal, u1, f"LibreOffice Calc has no --macro=fillDown CLI flag; selecting {rng_spec} in Name Box (e1) and pressing ctrl+d + ctrl+s is exact and instant.", a1))

    elif kind == "writer_pdf_export":
        src = f"~/{d}/{fn_doc}"
        dst_pdf = src.rsplit(".", 1)[0] + ".pdf"
        goal = f"Export {src} as a PDF file in the same directory."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = f"libreoffice --headless --convert-to pdf --outdir ~/{d} {src} && ls -lh {dst_pdf}"
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Convert {src} to PDF via libreoffice --headless",
            "subgoals": [f"[ACTIVE] Export {src} to PDF", "[TODO] Confirm PDF exists"],
        }
        out.append(_make_sample("office", goal, u1, "libreoffice --headless converts office documents to PDF cleanly without fragile print dialogs.", a1))

    else:  # impress_pptx_python
        title = rng.choice(["Q4 Roadmap", "Architecture Overview", "Release Summary", "Security Audit"])
        pptx_path = f"~/{d}/{proj}_pitch_deck.pptx"
        goal = f"Change the title on slide 1 of {pptx_path} to '{title}' and save it."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = _py_cmd(
            f"from pptx import Presentation; import os; p = os.path.expanduser({pptx_path!r}); "
            f"prs = Presentation(p); prs.slides[0].shapes.title.text = {title!r}; prs.save(p); "
            f"print('TITLE:', prs.slides[0].shapes.title.text)"
        )
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Update slide 1 title to '{title}' via python-pptx",
            "subgoals": [f"[ACTIVE] Update slide 1 title to '{title}'", "[TODO] Verify printed title"],
        }
        out.append(_make_sample("office", goal, u1, "Updating PPTX slide text via python-pptx in terminal is exact and avoids text-box selection misses.", a1))

    return out


def _gen_browser_episode(rng: random.Random, split: str) -> list[dict[str, Any]]:
    """Generate browser navigation, form-fill, scrolling, and visual-target delegation episodes."""
    out: list[dict[str, Any]] = []
    url, site_name = rng.choice(MOCK_SITES)
    kind = rng.choice(["open_and_search", "form_sequence", "scroll_to_button", "visual_icon_delegate"])
    query = rng.choice(["invoice 2026", "quarterly report", "wireless keyboard", "deployment guide", "API latency"])
    if split == "dev":
        query = "dev " + query

    if kind == "open_and_search":
        goal = f"Open {url} in the browser and search for '{query}'."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            "Firefox is open on a blank New Tab page.",
            [],
            {
                "TOP BAR": ["e1 button 'Back' @ (28,82)", "e2 entry 'Search with DuckDuckGo or enter address' @ (540,82)", "e3 button 'Menu' @ (1890,82)"],
                "MAIN AREA": ["o1 text 'New Tab' @ (960,300)"],
            },
        )
        a1 = {
            "action": "sequence",
            "steps": [
                {"action": "key", "keys": "ctrl+l"},
                {"action": "type", "text": url, "clear": True, "submit": True},
            ],
            "say": f"Navigate to {url}",
            "subgoals": [f"[ACTIVE] Open {url}", f"[TODO] Search for '{query}'"],
            "facts": {"site_url": url},
        }
        out.append(_make_sample("browser", goal, u1, f"Focus the address bar with ctrl+l and navigate to {url} in one sequence.", a1))

        u2 = _fmt_user_prompt(
            goal, 2, [f"[ACTIVE] Open {url}", f"[TODO] Search for '{query}'"], {"site_url": url}, None,
            f"Firefox shows {site_name} home page with a top search input box.",
            [f"Step 1: sequence navigate {url}", "Verify: screen changed (64.2% pixels)."],
            {
                "TOP BAR": ["e1 entry 'Search...' @ (680,145)", "e2 button 'Search' @ (920,145)"],
                "MAIN AREA": ["e3 link 'Dashboard' @ (160,240)", "e4 link 'Settings' @ (160,290)"],
            },
        )
        a2 = {
            "action": "type",
            "element_id": "e1",
            "text": query,
            "clear": True,
            "submit": True,
            "say": f"Search for '{query}' in {site_name}",
            "subgoals": [f"[DONE] Open {url}", f"[ACTIVE] Search for '{query}'"],
        }
        out.append(_make_sample("browser", goal, u2, f"The search input e1 is visible; click, type '{query}', and submit.", a2))

    elif kind == "form_sequence":
        title = f"{rng.choice(['Update', 'Fix', 'Review', 'Add', 'Refactor', 'Audit', 'Deploy', 'Verify'])} {rng.choice(['docs', 'header alignment', 'Q3 budget', 'CI badge', 'login timeout', 'cache policy', 'export button', 'table sort'])} #{rng.randint(10, 999)}"
        assignee = rng.choice(EMAILS)
        priority = rng.choice(["Low", "Medium", "High", "Urgent"])
        goal = f"Create a new item titled '{title}' assigned to '{assignee}' (priority {priority}) on {site_name} and click Save."
        y_off = rng.randint(-20, 40)
        step1 = rng.randint(1, 4)
        u1 = _fmt_user_prompt(
            goal, step1, None, {"site": site_name, "priority": priority}, None,
            f"{site_name} New Item dialog is open with empty Title, Assignee, and Priority fields and a Save button.",
            [f"Step 1: clicked New Item on {site_name}"],
            {
                "MAIN AREA": [
                    f"e1 entry 'Title' @ (640,{300 + y_off})",
                    f"e2 entry 'Assignee' @ (640,{370 + y_off})",
                    f"e3 combobox 'Priority' @ (640,{440 + y_off})",
                    f"e4 button 'Save' @ (820,{520 + y_off})",
                    f"e5 button 'Cancel' @ (720,{520 + y_off})",
                ],
            },
        )
        sg1 = [
            f"[ACTIVE] Fill Title, Assignee, and Priority ({priority})",
            "[TODO] Click Save",
            "[TODO] Verify item appears in list",
        ]
        a1 = {
            "action": "sequence",
            "steps": [
                {"action": "type", "element_id": "e1", "text": title, "clear": True, "submit": False},
                {"action": "type", "element_id": "e2", "text": assignee, "clear": True, "submit": False},
                {"action": "type", "element_id": "e3", "text": priority, "clear": True, "submit": True},
            ],
            "say": f"Fill Title='{title}', Assignee='{assignee}', and Priority='{priority}'",
            "subgoals": sg1,
        }
        out.append(_make_sample("browser", goal, u1, "Fill all three requested fields (Title e1, Assignee e2, Priority e3) in one 3-step sequence, then click Save next turn.", a1))

        u2 = _fmt_user_prompt(
            goal, step1 + 1, sg1, {"site": site_name, "priority": priority}, None,
            f"{site_name} New Item dialog shows Title='{title}', Assignee='{assignee}', Priority='{priority}', ready to Save.",
            [f"Step {step1}: filled Title, Assignee, and Priority", "Verify: screen changed (11.3% pixels)."],
            {
                "MAIN AREA": [
                    f"e1 entry 'Title' @ (640,{300 + y_off})",
                    f"e2 entry 'Assignee' @ (640,{370 + y_off})",
                    f"e3 combobox 'Priority' @ (640,{440 + y_off})",
                    f"e4 button 'Save' @ (820,{520 + y_off})",
                    f"e5 button 'Cancel' @ (720,{520 + y_off})",
                ],
            },
        )
        a2 = {
            "action": "click",
            "element_id": "e4",
            "say": "Click Save to submit the new item",
            "subgoals": [
                f"[DONE] Fill Title, Assignee, and Priority ({priority})",
                "[ACTIVE] Click Save",
                "[TODO] Verify item appears in list",
            ],
        }
        out.append(_make_sample("browser", goal, u2, "Title, Assignee, and Priority are all populated; click Save (e4) to create the item.", a2))

    elif kind == "scroll_to_button":
        btn = rng.choice(["Export JSON", "Download CSV", "Reset Defaults", "Delete Cache", "Save Preferences", "Show API Key", "Import Settings", "Confirm Order"])
        section = rng.choice(["Preferences", "Account", "Billing", "Integrations", "Advanced", "Security"])
        amt = rng.choice([5, 6, 7, 8])
        goal = f"Scroll down on the {site_name} {section} page and click '{btn}'."
        u1 = _fmt_user_prompt(
            goal, rng.randint(1, 3), None, {"page": f"{site_name} {section}"}, None,
            f"{site_name} {section} page is at the top; '{btn}' is below the fold.",
            [],
            {
                "TOP BAR": ["e1 link 'General' @ (200,150)", f"e2 link '{section}' @ (340,150)"],
                "MAIN AREA": ["e3 checkbox 'Email alerts' @ (420,380)", "e4 checkbox 'Desktop alerts' @ (420,440)"],
            },
        )
        a1 = {
            "action": "scroll",
            "direction": "down",
            "amount": amt,
            "say": f"Scroll down to reveal {btn} button",
            "subgoals": [f"[ACTIVE] Scroll down to {btn}", f"[TODO] Click {btn}"],
        }
        out.append(_make_sample("browser", goal, u1, f"'{btn}' is not visible yet; scroll down first before trying to click.", a1))

    else:  # visual_icon_delegate
        icon, place = rng.choice([
            ("gear settings icon", "top-right corner of the canvas toolbar"),
            ("magnifying glass zoom-in icon", "bottom-left corner of the map viewer"),
            ("pencil edit icon", "right side of the selected card header"),
            ("trash bin delete icon", "hover toolbar on the second row"),
            ("download arrow icon", "top-right of the embedded PDF preview"),
            ("filter funnel icon", "header of the Amount column"),
            ("three-dot overflow menu icon", "top-right of the chart widget"),
            ("plus add-layer icon", "bottom-left of the Layers panel"),
        ])
        app_lbl = rng.choice(["Canvas Workspace", "Chart Studio", "Document Preview", "Map Explorer", "Design Board", "Media Inspector"])
        goal = f"Click the {icon} in the {place} inside {app_lbl} ({site_name})."
        u1 = _fmt_user_prompt(
            goal, rng.randint(1, 4), None, None, None,
            f"{app_lbl} is visible inside {site_name} with an unlabeled {icon} in the {place}.",
            [],
            {
                "TOP BAR": ["e1 entry 'Address bar' @ (540,82)"],
                "MAIN AREA": [f"o1 text '{app_lbl}' @ ({rng.randint(180,260)},170)"],
            },
        )
        a1 = {
            "action": "click",
            "target": f"{icon} in the {place}",
            "say": f"Delegate visual {icon} click to Actor Pro 4B grounder",
            "subgoals": [f"[ACTIVE] Click {icon}", "[TODO] Verify panel or action triggers"],
        }
        out.append(_make_sample("browser", goal, u1, f"The {icon} has no AT-SPI2 or OCR ID, so delegate a precise visual `target` description to Actor Pro 4B.", a1))

    return out


def _gen_dev_creative_episode(rng: random.Random, split: str) -> list[dict[str, Any]]:
    """Generate VS Code, GIMP, Thunderbird, VLC, and File Manager episodes."""
    out: list[dict[str, Any]] = []
    kind = rng.choice(["vscode_setting", "gimp_image_resize", "file_manager_dblclick", "vlc_hotkey", "thunderbird_compose"])
    proj = rng.choice(PROJECTS)
    if split == "dev":
        proj = f"dev_{proj}"

    if kind == "vscode_setting":
        desc, key, val = rng.choice(VSCODE_SETTINGS)
        goal = f"Configure VS Code in workspace '{proj}' to {desc}."
        u1 = _fmt_user_prompt(
            goal, rng.randint(1, 3), None, {"workspace": proj}, None,
            f"VS Code is open with workspace folder '{proj}'.",
            [],
            {"TOP BAR": ["e1 button 'File' @ (40,36)", "e2 button 'Edit' @ (82,36)"], "LEFT SIDEBAR": ["e3 button 'Explorer' @ (24,110)", "e4 button 'Manage' @ (24,1020)"]},
        )
        cmd = _py_cmd(
            "import json, os; p = os.path.expanduser('~/.config/Code/User/settings.json'); "
            "os.makedirs(os.path.dirname(p), exist_ok=True); "
            "d = json.load(open(p)) if os.path.exists(p) else {}; "
            f"d[{key!r}] = {val!r}; json.dump(d, open(p, 'w'), indent=4); print(p, d[{key!r}])"
        )
        a1 = {
            "action": "run_in_terminal",
            "cmd": cmd,
            "open_new": True,
            "say": f"Update VS Code settings.json: {key}={val}",
            "subgoals": [f"[ACTIVE] Set {key}={val} in ~/.config/Code/User/settings.json", "[TODO] Verify EXIT=0"],
            "facts": {"vscode_settings": "~/.config/Code/User/settings.json"},
        }
        out.append(_make_sample("dev_creative", goal, u1, "VS Code hot-reloads ~/.config/Code/User/settings.json automatically; editing it via Python is exact and instant.", a1))

    elif kind == "gimp_image_resize":
        img = f"{proj}_{rng.randint(1, 50)}_{rng.choice(FILES_IMG)}"
        w, h = rng.choice([(800, 600), (1024, 768), (640, 480), (1280, 720), (512, 512)])
        out_img = img.rsplit(".", 1)[0] + f"_{w}x{h}.png"
        src_img = f"~/Pictures/{img}"
        dst_img = f"~/Pictures/{out_img}"
        goal = f"Resize {src_img} to {w}x{h} pixels and save it as {dst_img}."
        u1 = _fmt_user_prompt(goal, 1, None, None, None, "Desktop visible.", [], _desktop_base_zones(rng))
        cmd = _py_cmd(
            f"from PIL import Image; import os; "
            f"im = Image.open(os.path.expanduser({src_img!r})).resize(({w}, {h}), Image.Resampling.LANCZOS); "
            f"out = os.path.expanduser({dst_img!r}); im.save(out); print(im.size, out)"
        )
        a1 = {
            "action": "run_in_terminal", "cmd": cmd, "open_new": True,
            "say": f"Resize {img} to {w}x{h} and save as {out_img}",
            "subgoals": [f"[ACTIVE] Resize {src_img} -> {out_img}", "[TODO] Confirm saved dimensions"],
        }
        out.append(_make_sample("dev_creative", goal, u1, "Exact pixel resizing with PIL LANCZOS in terminal avoids GIMP export dialog pitfalls.", a1))

    elif kind == "file_manager_dblclick":
        fn = f"{proj}_{rng.randint(1, 99)}_{rng.choice(FILES_DOC + FILES_XLSX + FILES_TXT)}"
        px, py = rng.randint(120, 320), rng.randint(140, 360)
        goal = f"Open the file '{fn}' located on the Desktop."
        u1 = _fmt_user_prompt(
            goal, 1, None, None, None,
            f"Ubuntu Desktop is visible with an icon labeled '{fn}'.",
            [],
            _desktop_base_zones(rng, extra_main=[f"o1 text '{fn}' @ ({px},{py})"]),
        )
        a1 = {
            "action": "double_click",
            "element_id": "o1",
            "say": f"Double-click desktop icon {fn}",
            "subgoals": [f"[ACTIVE] Open {fn} via double_click", "[TODO] Confirm app window opens"],
        }
        out.append(_make_sample("dev_creative", goal, u1, f"Desktop icons on Ubuntu GNOME require double_click, never single click. Double-click o1 ({fn}).", a1))

    elif kind == "vlc_hotkey":
        app_name = rng.choice(list(APP_SHORTCUTS.keys()))
        desc, keys_or_steps, say = rng.choice(APP_SHORTCUTS[app_name])
        goal = f"In {app_name} ({proj}), use the keyboard shortcut to {desc}."
        u1 = _fmt_user_prompt(
            goal, rng.randint(1, 5), None, {"active_app": app_name}, None,
            f"{app_name} window is focused on '{proj}'.",
            [],
            {"TOP BAR": ["e1 button 'File' @ (35,40)", "e2 button 'Edit' @ (80,40)"], "MAIN AREA": [f"e3 document '{app_name}' @ (960,540)"]},
        )
        if isinstance(keys_or_steps, list):
            a1 = {
                "action": "sequence",
                "steps": keys_or_steps,
                "say": say,
                "subgoals": [f"[ACTIVE] Run shortcut sequence to {desc}", "[TODO] Verify effect"],
            }
            think = f"Executing '{desc}' in {app_name} needs two keystrokes in order, so batch them in one sequence."
        else:
            a1 = {
                "action": "key", "keys": keys_or_steps, "say": say,
                "subgoals": [f"[ACTIVE] Press {keys_or_steps} to {desc}", "[TODO] Verify effect"],
            }
            think = f"Pressing {keys_or_steps} in {app_name} executes '{desc}' directly without hunting through menus."
        out.append(_make_sample("dev_creative", goal, u1, think, a1))

    else:  # thunderbird_compose
        to_addr = rng.choice(EMAILS)
        subj = f"{rng.choice(['Project Update', 'Weekly Sync', 'Budget Attached', 'Release Ready', 'Audit Follow-up'])} - {proj} #{rng.randint(1, 99)}"
        body = rng.choice(["Hi, please review the attached report.", "All checks are green for deployment.", "Let me know if any changes are needed.", "Updated files are ready in the shared folder."])
        goal = f"In Thunderbird, compose and send an email to {to_addr} with subject '{subj}' and body '{body}'."
        u1 = _fmt_user_prompt(
            goal, rng.randint(1, 3), None, None, None,
            "Thunderbird Write window is open with To, Subject, and message body fields and a Send button.",
            [],
            {
                "TOP BAR": ["e1 button 'Send' @ (48,96)", "e2 button 'Attach' @ (420,96)"],
                "MAIN AREA": [
                    "e3 entry 'To' @ (360,180)",
                    "e4 entry 'Subject' @ (360,235)",
                    "e5 document 'Message body' @ (480,420)",
                ],
            },
        )
        a1 = {
            "action": "sequence",
            "steps": [
                {"action": "type", "element_id": "e3", "text": to_addr, "submit": True},
                {"action": "type", "element_id": "e4", "text": subj, "submit": False},
                {"action": "type", "element_id": "e5", "text": body, "submit": False},
            ],
            "say": "Fill To, Subject, and Body fields in Thunderbird",
            "subgoals": ["[ACTIVE] Fill email fields", "[TODO] Click Send and verify"],
        }
        out.append(_make_sample("dev_creative", goal, u1, "Batch filling To (e3), Subject (e4), and Body (e5) in one sequence, then click Send next step.", a1))

    return out


def _gen_recovery_episode(rng: random.Random, split: str) -> list[dict[str, Any]]:
    """Adversarial turns teaching failure recovery, anti-loop, critic rejection, and honest `fail`."""
    out: list[dict[str, Any]] = []
    kind = rng.choice(["single_to_double", "blacklist_switch_terminal", "critic_rejected_unsaved", "checklist_rejected", "impossible_fail"])

    if kind == "single_to_double":
        fn = f"{rng.choice(PROJECTS)}_{rng.randint(1, 99)}_{rng.choice(FILES_DOC + FILES_XLSX)}"
        px, py = rng.randint(110, 340), rng.randint(140, 420)
        goal = f"Open {fn} on the Desktop."
        u = _fmt_user_prompt(
            goal, rng.randint(2, 4),
            [f"[ACTIVE] Open {fn}"],
            None,
            [f"click 'Click {fn}' @ ({px}, {py}) -> NO EFFECT"],
            f"Desktop is still visible with icon '{fn}' selected (highlighted) but not opened.",
            [
                f"Step 1: click {fn} @ ({px}, {py})",
                f"Verify: last action 'Click {fn}' had NO EFFECT (screen unchanged). (Hint: desktop/file icons need `double_click`, or use `run_in_terminal` / another control.)",
            ],
            _desktop_base_zones(rng, extra_main=[f"o1 text '{fn}' @ ({px},{py})"]),
        )
        a = {
            "action": "double_click",
            "element_id": "o1",
            "say": f"Double-click {fn} instead of single click",
            "subgoals": [f"[ACTIVE] Open {fn} via double_click"],
        }
        out.append(_make_sample("recovery", goal, u, "Single-clicking a desktop icon only selects it and is blacklisted in FAILED ATTEMPTS. Switch to double_click on o1.", a))

    elif kind == "blacklist_switch_terminal":
        fn = f"{rng.choice(PROJECTS)}_{rng.randint(1, 99)}_{rng.choice(FILES_TXT)}"
        d = rng.choice(DIRS)
        prefix = rng.choice(["archived", "final", "v2", "clean", "reviewed"])
        goal = f"Rename ~/{d}/{fn} to ~/{d}/{prefix}_{fn}."
        u = _fmt_user_prompt(
            goal, rng.randint(3, 5),
            [f"[ACTIVE] Rename {fn} to {prefix}_{fn}"],
            None,
            [f"right_click 'Right click {fn}' @ (310, 260) -> NO EFFECT", "click 'Rename' @ (360, 410) -> NO EFFECT"],
            "Files app is still showing the old filename with no rename dialog open.",
            ["Step 2: click Rename", "Verify: last action 'Rename' had NO EFFECT (screen unchanged). (Switch strategy immediately.)"],
            _desktop_base_zones(rng, extra_main=[f"o1 text '{fn}' @ (310,260)"]),
        )
        a = {
            "action": "run_in_terminal",
            "cmd": f"mv ~/{d}/{fn} ~/{d}/{prefix}_{fn} && ls -la ~/{d}/{prefix}_{fn}",
            "open_new": True,
            "say": f"Switch to terminal and rename {fn} reliably with mv",
            "subgoals": [f"[ACTIVE] Rename {fn} via terminal mv", "[TODO] Confirm EXIT=0"],
        }
        out.append(_make_sample("recovery", goal, u, "GUI rename attempts failed twice and are blacklisted. Switch immediately to `run_in_terminal` with `mv`.", a))

    elif kind == "critic_rejected_unsaved":
        fn = f"{rng.choice(PROJECTS)}_{rng.randint(1, 99)}_{rng.choice(FILES_TXT + FILES_XLSX)}"
        app = rng.choice(["LibreOffice Calc", "Text Editor", "VS Code", "LibreOffice Writer"])
        goal = f"Edit {fn} in {app} and save your changes."
        u = _fmt_user_prompt(
            goal, rng.randint(4, 9),
            [f"[DONE] Edit {fn}", "[DONE] Save changes"],
            {"file": fn, "app": app},
            None,
            f"{app} window title shows `*{fn} - Unsaved` with the updated content visible.",
            [
                "Step 4: type updated text",
                "Visual Critic REJECTED done: Window title still shows an unsaved '*' indicator; press Ctrl+S to save first. Fix this before finishing.",
            ],
            {"TOP BAR": ["e1 button 'Save' @ (64,84)"], "MAIN AREA": [f"o1 text '*{fn}' @ (480,32)"]},
        )
        a = {
            "action": "key",
            "keys": "ctrl+s",
            "say": f"Save {fn} with Ctrl+S to clear unsaved marker",
            "subgoals": [f"[DONE] Edit {fn}", "[ACTIVE] Save changes with Ctrl+S"],
        }
        out.append(_make_sample("recovery", goal, u, "Visual Critic caught an unsaved '*' marker. Press ctrl+s now and verify it clears before emitting done.", a))

    elif kind == "checklist_rejected":
        d = rng.choice(DIRS)
        fn = f"{rng.choice(PROJECTS)}_{rng.randint(1, 99)}_{rng.choice(FILES_CSV)}"
        goal = f"Clean ~/{d}/{fn} and verify the output file exists with non-zero size."
        u = _fmt_user_prompt(
            goal, rng.randint(3, 6),
            [f"[DONE] Clean ~/{d}/{fn}", "[TODO] Verify output file size"],
            {"file": f"~/{d}/{fn}"},
            None,
            "GNOME Terminal is focused.",
            ["Checklist REJECTED done: unfinished subgoals remain: ['[TODO] Verify output file size']. Complete them first."],
            {"MAIN AREA": ["o1 text 'user@ubuntu:~$' @ (180,240)"]},
        )
        a = {
            "action": "run_in_terminal",
            "cmd": f"ls -lh ~/{d}/{fn} && head -n 5 ~/{d}/{fn}",
            "open_new": False,
            "say": "Verify output file size and header in terminal",
            "subgoals": [f"[DONE] Clean ~/{d}/{fn}", "[ACTIVE] Verify output file size"],
        }
        out.append(_make_sample("recovery", goal, u, "The checklist still has an unfinished verification subgoal. Check the file size and first lines in the focused terminal.", a))

    else:  # impossible_fail
        ext = rng.choice(["db", "sqlite", "xlsx", "pdf", "json"])
        yr = rng.randint(2028, 2035)
        missing = f"~/{rng.choice(DIRS)}/nonexistent_{rng.choice(PROJECTS)}_{yr}.{ext}"
        goal = f"Open {missing} and extract its summary report."
        u = _fmt_user_prompt(
            goal, rng.randint(3, 5),
            ["[DONE] Check whether target file exists anywhere on disk", "[ACTIVE] Report inability if missing"],
            {"checked_path": missing, "find_result": "empty"},
            None,
            f"GNOME Terminal shows `ls: cannot access '{missing}': No such file or directory`, `find ~ -name '*{yr}.{ext}'` returned nothing, and `EXIT=0`.",
            ["Step 2: run_in_terminal searched home directory", "Verify: screen changed (12.0% pixels)."],
            {"MAIN AREA": ["o1 text 'No such file or directory' @ (300,260)", "o2 text 'EXIT=0' @ (220,310)"]},
        )
        a = {
            "action": "fail",
            "say": f"Cannot extract summary: {missing} does not exist anywhere under the home directory.",
        }
        out.append(_make_sample("recovery", goal, u, f"We verified via terminal search that {missing} does not exist anywhere on the machine, so this task is strictly impossible.", a))

    return out


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def _ngrams(s: str, n: int = 8) -> set[str]:
    toks = _normalize_text(s).split()
    if len(toks) < n:
        return {_normalize_text(s)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_goal_texts(obj: Any) -> list[str]:
    """Extract all string instructions/goals from a dict or list (including list-valued `goal` fields)."""
    out: list[str] = []
    if isinstance(obj, dict):
        for field in ("instruction", "goal", "goals"):
            val = obj.get(field)
            if isinstance(val, str) and val.strip():
                out.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        out.append(item)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_goal_texts(item))
    return out


def load_eval_instructions(paths: list[pathlib.Path]) -> tuple[set[str], set[str]]:
    exact: set[str] = set()
    grams: set[str] = set()
    for p in paths:
        if not p.exists():
            raise ValueError(f"Evaluation decontamination source does not exist: {p}")
        files = (
            [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix in (".json", ".jsonl")]
            if p.is_dir()
            else [p]
        )
        loaded_from_source = 0
        for f in files:
            try:
                raw = f.read_text(encoding="utf-8", errors="ignore")
                if f.suffix == ".jsonl":
                    for ln in raw.splitlines():
                        if not ln.strip():
                            continue
                        for txt in _extract_goal_texts(json.loads(ln)):
                            exact.add(_normalize_text(txt))
                            grams |= _ngrams(txt)
                            loaded_from_source += 1
                else:
                    for txt in _extract_goal_texts(json.loads(raw)):
                        exact.add(_normalize_text(txt))
                        grams |= _ngrams(txt)
                        loaded_from_source += 1
            except Exception:
                continue
        if loaded_from_source == 0:
            raise ValueError(f"Evaluation decontamination source yielded zero usable goals/instructions: {p}")
    return exact, grams


def is_contaminated(goal: str, eval_exact: set[str], eval_grams: set[str]) -> bool:
    norm = _normalize_text(goal)
    if norm in eval_exact:
        return True
    if eval_grams and (_ngrams(goal) & eval_grams):
        return True
    return False


def generate_dataset(
    n_train: int = 8000,
    n_dev: int = 400,
    seed: int = 42,
    decontam_paths: list[pathlib.Path] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    eval_exact, eval_grams = load_eval_instructions(decontam_paths or [])
    generators = [
        (_gen_os_terminal_episode, 0.25),
        (_gen_office_episode, 0.20),
        (_gen_browser_episode, 0.20),
        (_gen_dev_creative_episode, 0.15),
        (_gen_recovery_episode, 0.20),
    ]
    fns, weights = zip(*generators)

    def build_split(
        target_n: int,
        split: str,
        split_seed: int,
        forbidden_goals: set[str],
    ) -> tuple[list[dict[str, Any]], set[str], int]:
        rng = random.Random(split_seed)
        rows: list[dict[str, Any]] = []
        used_goals: set[str] = set()
        seen_hashes: set[str] = set()
        dropped_contam = 0
        attempts = 0
        while len(rows) < target_n and attempts < max(target_n * 12, 500):
            attempts += 1
            fn = rng.choices(fns, weights=weights, k=1)[0]
            ep = fn(rng, split)
            if not ep:
                continue
            ep_goals = {_normalize_text(r["goal"]) for r in ep}
            if ep_goals & forbidden_goals:
                continue
            if any(is_contaminated(r["goal"], eval_exact, eval_grams) for r in ep):
                dropped_contam += len(ep)
                continue
            added_any = False
            for row in ep:
                h = hashlib.sha256((row["messages"][1]["content"] + row["messages"][2]["content"]).encode()).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rows.append(row)
                used_goals.add(_normalize_text(row["goal"]))
                added_any = True
                if len(rows) >= target_n:
                    break
            if added_any:
                used_goals |= ep_goals
        return rows, used_goals, dropped_contam

    # Build dev first and reserve every dev task goal exclusively for dev before generating train,
    # guaranteeing zero task-level overlap even when background desktop icons vary.
    dev_rows, dev_goals, drop_dv = build_split(n_dev, "dev", seed + 10007, forbidden_goals=set())
    train_rows, train_goals, drop_tr = build_split(n_train, "train", seed, forbidden_goals=dev_goals)

    assert dev_goals.isdisjoint(train_goals), "Task goal leaked across train/dev splits"

    cats: dict[str, int] = {}
    for r in train_rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    stats = {
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "dropped_eval_overlap": drop_tr + drop_dv,
        "eval_exact_loaded": len(eval_exact),
        "unique_train_goals": len(train_goals),
        "unique_dev_goals": len(dev_goals),
        "by_category": cats,
    }
    return train_rows, dev_rows, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic Obuntu-Cortex-4B training data")
    ap.add_argument("--out", required=True, help="Output directory for train.jsonl, dev.jsonl, stats.json")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--decontam", action="append", default=[], help="Optional EVAL_ONLY file/dir paths to guarantee zero overlap")
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_rows, dev_rows, stats = generate_dataset(
        n_train=args.n_train,
        n_dev=args.n_dev,
        seed=args.seed,
        decontam_paths=[pathlib.Path(p) for p in args.decontam],
    )
    (out / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (out / "dev.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
