"""Obuntu action schema: "everything the OS can do", read from the repo (no execution).

Sources (all static, nothing is run):
  * overlay/usr/share/obuntu/menu/obuntu-menu.json   menu actions and their submenu path
  * overlay/usr/share/obuntu/hypr/bindings.conf      Hyprland binds with `# @desc: Group | text`
  * overlay/usr/local/bin/obuntu-*                   "Usage:" lines, argparse sub-commands
  * computer/providers/base.py + jsonplan.py         Pilot's action kinds (the policy model's output)

Every action gets a stable id, a label, how to run it (argv for menu/CLI actions, keys for
binds), slots for parameterised actions (workspace number, volume, theme...) and a safety
class: "safe", "confirm" (ask first: removes, power, wipes, installs) or "blocked" (never
from voice/router without the Pilot approval card).

Pure stdlib. Used by gen_actions, gen_router, gen_eval and voice_adapt.
"""
from __future__ import annotations

import json
import pathlib
import re
import shlex
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import obuntu_paths as _paths  # noqa: E402

OVERLAY = _paths.overlay_dir()
MENU_JSON = OVERLAY / "usr/share/obuntu/menu/obuntu-menu.json"
BINDINGS = OVERLAY / "usr/share/obuntu/hypr/bindings.conf"
BIN_DIR = OVERLAY / "usr/local/bin"
THEMES_DIR = OVERLAY / "usr/share/obuntu/themes"
LIB_DIR = _paths.obuntu_lib_dir()

SCHEMA_VERSION = 1

# Words that make an action need the person's OK before it runs (router/voice never auto-run).
CONFIRM_RE = re.compile(
    r"\b(remove|uninstall|purge|wipe|delete|erase|reset|reboot|restart|shutdown|poweroff|power off|"
    r"logout|log out|hibernate|suspend|close-all|close all|install|update --now|upgrade|format|"
    r"factory|leave|join a domain|firmware|bios|kill)\b", re.I)
BLOCKED_RE = re.compile(r"\b(sudo\s+rm|rm -rf|mkfs|dd if=)\b", re.I)

# Pilot action kinds, kept in sync with computer/providers/base.py by tests (test_pilot_kinds_match).
PILOT_PIXEL_KINDS = (
    "click", "double_click", "triple_click", "right_click", "middle_click",
    "move", "drag", "scroll", "type", "key", "wait", "screenshot",
)
PILOT_SEMANTIC_KINDS = (
    "open_app", "open_url", "focus_window", "switch_tab", "recipe", "macro", "set",
    "element_click", "element_type", "hover", "extract_text", "locate_visual",
)
PILOT_CONTROL_KINDS = ("done", "ask_user", "noop")
# jsonplan's one-action-per-turn JSON (what a small local policy model emits)
PLAN_ELEMENT_ACTIONS = (
    "click", "type", "key", "scroll", "hover", "open_app", "open_url", "focus_window",
    "switch_tab", "recipe", "macro", "set", "extract_text", "wait", "ask_user", "done",
)
PLAN_PIXEL_ACTIONS = (
    "click", "double_click", "right_click", "move", "drag", "type", "key", "scroll",
    "open_app", "open_url", "focus_window", "set", "wait", "ask_user", "done",
)

NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
             8: "eight", 9: "nine", 10: "ten"}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48] or "x"


def clean_label(label: str) -> str:
    """'Ask AI / Pilot (@) (Super+A)' -> 'Ask AI / Pilot'. Drops shortcut hints, icons and (notes)."""
    s = re.sub(r"\((?:[^()]*)\)", " ", label or "")
    s = s.replace("…", " ").replace("...", " ").replace("↔", " or ")
    s = re.sub(r"[^\w\s/&'+.-]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" /-")


def safety_for(*texts: str) -> str:
    t = " ".join(x for x in texts if x)
    if BLOCKED_RE.search(t):
        return "blocked"
    return "confirm" if CONFIRM_RE.search(t) else "safe"


def _argv(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return [cmd]


# ---------------------------------------------------------------------------- menu
def load_menu_actions(path: pathlib.Path = MENU_JSON) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    menus = data.get("menus") or {}
    titles = {k: clean_label(str(m.get("title", k)).rstrip(".")) for k, m in menus.items()}

    def trail(key: str) -> list[str]:
        out, seen = [], set()
        while key and key in menus and key != "root" and key not in seen:
            seen.add(key)
            out.insert(0, titles[key])
            key = str(menus[key].get("parent") or "root")
        return out

    actions = []
    for key, m in menus.items():
        for it in m.get("items") or []:
            if "action" not in it:
                continue
            label = str(it.get("label", it.get("id", "")))
            cmd = str(it["action"])
            path_ = trail(key)
            actions.append({
                "id": f"menu.{key}.{it.get('id') or slug(label)}",
                "source": "menu",
                "label": label,
                "phrase": clean_label(label),
                "path": path_,
                "menu": key,
                "exec": cmd,
                "argv": _argv(cmd),
                "when": it.get("when", ""),
                "safety": safety_for(label, cmd, key),
                "slots": {},
            })
    return actions


# ---------------------------------------------------------------------------- binds
_BIND_RE = re.compile(r"^(bind[a-z]*)\s*=\s*([^,]*),\s*([^,]+),\s*([^,#]+?)\s*(?:,\s*([^#]*?))?\s*(?:#\s*@desc:\s*(.*))?$")
_MODS = {"$mod": "Super", "SUPER": "Super", "CTRL": "Ctrl", "ALT": "Alt", "SHIFT": "Shift"}


def _keys(mods: str, key: str) -> str:
    parts = [_MODS.get(m, m.title()) for m in mods.split() if m]
    k = key.strip()
    k = {"Return": "Return", "Space": "Space", "grave": "`", "COMMA": "Comma", "minus": "Minus",
         "equal": "Equal"}.get(k, k if len(k) > 1 else k.upper())
    return "+".join(parts + [k])


def load_bind_actions(path: pathlib.Path = BINDINGS) -> list[dict[str, Any]]:
    """Binds that have an @desc. Per-number workspace binds are folded into one slotted action."""
    out: list[dict[str, Any]] = []
    folded: dict[str, dict[str, Any]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln.startswith("bind") or "@desc:" not in ln:
            continue
        m = _BIND_RE.match(ln)
        if not m:
            continue
        kind, mods, key, dispatcher, arg, desc = m.groups()
        group, _, text = (desc or "").partition("|")
        group, text = group.strip(), text.strip() or group.strip()
        keys = _keys(mods, key)
        dispatcher, arg = dispatcher.strip(), (arg or "").strip()
        wsm = re.fullmatch(r"(workspace|movetoworkspace|movetoworkspacesilent)", dispatcher)
        if wsm and re.fullmatch(r"\d+", arg):
            fid = f"bind.{dispatcher}"
            act = folded.get(fid)
            if act is None:
                generic = re.sub(r"\s*\d+$", " {n}", text)
                act = {
                    "id": fid, "source": "bind", "label": generic, "phrase": clean_label(generic.replace("{n}", "")),
                    "path": [group], "keys": re.sub(r"\+[^+]+$", "+{n}", keys),
                    "exec": f"hyprctl dispatch {dispatcher} {{n}}",
                    "argv": ["hyprctl", "dispatch", dispatcher, "{n}"],
                    "safety": "safe", "slots": {"n": {"type": "integer", "minimum": 1, "maximum": 10}},
                }
                folded[fid] = act
                out.append(act)
            continue
        if dispatcher == "exec":
            cmd = arg
            argv = _argv(cmd)
        else:
            cmd = f"hyprctl dispatch {dispatcher} {arg}".strip()
            argv = ["hyprctl", "dispatch", dispatcher] + ([arg] if arg else [])
        out.append({
            "id": f"bind.{slug(group)}.{slug(text)}",
            "source": "bind", "label": text, "phrase": clean_label(text), "path": [group],
            "keys": keys, "bind_kind": kind, "exec": cmd, "argv": argv,
            "safety": safety_for(text, cmd), "slots": {},
        })
    # de-duplicate ids (two binds can share a description)
    seen: dict[str, int] = {}
    for a in out:
        n = seen.get(a["id"], 0)
        seen[a["id"]] = n + 1
        if n:
            a["id"] = f"{a['id']}-{n + 1}"
    return out


# ---------------------------------------------------------------------------- CLIs
_USAGE_RE = re.compile(r"Usage:\s*(obuntu-[\w-]+)\s+([^\"'\n]*)")
_ADD_PARSER_RE = re.compile(r"add_parser\(\s*[\"']([\w-]+)[\"'](?:[^)]*?help\s*=\s*[\"']([^\"']+)[\"'])?")


def _usage_subcommands(spec: str) -> list[str]:
    """'{region|monitor|window [--edit]|edit [file]}' -> ['region', 'monitor', 'window', 'edit']."""
    spec = spec.strip()
    m = re.match(r"^\{(.*)\}", spec)
    if m:
        body, depth, cur, parts = m.group(1), 0, "", []
        for ch in body:
            if ch in "[{(":
                depth += 1
            elif ch in "]})":
                depth -= 1
            if ch == "|" and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
        words = [p.strip().split(" ")[0] for p in parts]
    else:
        first = spec.split(" ")[0]
        words = [first] if re.fullmatch(r"[a-z][\w-]*", first) else []
    return [w for w in words if re.fullmatch(r"[a-z][\w-]*", w)]


def load_cli_actions(bin_dir: pathlib.Path = BIN_DIR) -> list[dict[str, Any]]:
    """Sub-commands of obuntu-* tools, read from their source text. Never runs them."""
    out: list[dict[str, Any]] = []
    for f in sorted(bin_dir.glob("obuntu-*")):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        subs: dict[str, str] = {}
        for m in _USAGE_RE.finditer(text):
            if m.group(1) != f.name:
                continue
            for w in _usage_subcommands(m.group(2)):
                subs.setdefault(w, "")
        for m in _ADD_PARSER_RE.finditer(text):
            subs.setdefault(m.group(1), m.group(2) or "")
        for sub, helptext in subs.items():
            cmd = f"{f.name} {sub}"
            out.append({
                "id": f"cli.{f.name}.{sub}", "source": "cli", "label": helptext or cmd,
                "phrase": clean_label((helptext or f"{f.name.removeprefix('obuntu-')} {sub}").replace("-", " ")),
                "path": [f.name], "exec": cmd, "argv": [f.name, sub],
                "safety": safety_for(cmd, helptext), "slots": {},
            })
    return out


# ---------------------------------------------------------------------------- slotted extras
def theme_names(themes_dir: pathlib.Path = THEMES_DIR) -> list[str]:
    return sorted(p.name for p in themes_dir.iterdir() if (p / "colors.toml").is_file()) if themes_dir.is_dir() else []


def known_apps() -> list[str]:
    """App names the voice router already knows (single source of truth: voice.router.KNOWN_APPS)."""
    try:
        sys.path.insert(0, str(LIB_DIR))
        from voice import router as voice_router  # type: ignore
        return sorted(voice_router.KNOWN_APPS)
    except Exception:
        return ["firefox", "files", "terminal", "settings", "calculator", "code", "spotify"]
    finally:
        if sys.path and sys.path[0] == str(LIB_DIR):
            sys.path.pop(0)


def slotted_actions() -> list[dict[str, Any]]:
    """Parameterised OS actions that mirror voice.router.quick_action and Pilot semantic kinds."""
    vol = "@DEFAULT_AUDIO_SINK@"
    themes = theme_names()
    return [
        {"id": "os.open_app", "source": "pilot", "label": "Open an app", "phrase": "open {app}", "path": ["Apps"],
         "exec": "obuntu-computer open-app {app}", "argv": ["obuntu-computer", "open-app", "{app}"], "safety": "safe",
         "slots": {"app": {"type": "string", "examples": known_apps()}}, "pilot": {"kind": "open_app", "target": "{app}"}},
        {"id": "os.close_app", "source": "pilot", "label": "Close an app", "phrase": "close {app}", "path": ["Windows"],
         "exec": "hyprctl dispatch closewindow class:{app}", "argv": ["hyprctl", "dispatch", "closewindow", "class:(?i){app}"],
         "safety": "safe", "slots": {"app": {"type": "string", "examples": known_apps()}}},
        {"id": "os.open_url", "source": "pilot", "label": "Open a website", "phrase": "go to {url}", "path": ["Web"],
         "exec": "obuntu-computer open-url {url}", "argv": ["obuntu-computer", "open-url", "{url}"], "safety": "safe",
         "slots": {"url": {"type": "string", "format": "uri"}}, "pilot": {"kind": "open_url", "text": "{url}"}},
        {"id": "os.web_search", "source": "pilot", "label": "Search the web", "phrase": "search for {query}", "path": ["Web"],
         "exec": "obuntu-computer open-url https://duckduckgo.com/?q={query}",
         "argv": ["obuntu-computer", "open-url", "https://duckduckgo.com/?q={query}"], "safety": "safe",
         "slots": {"query": {"type": "string"}}},
        {"id": "os.volume_set", "source": "voice", "label": "Set the volume", "phrase": "set volume to {pct} percent",
         "path": ["Sound"], "exec": f"wpctl set-volume {vol} {{pct}}%", "argv": ["wpctl", "set-volume", vol, "{pct}%"],
         "safety": "safe", "slots": {"pct": {"type": "integer", "minimum": 0, "maximum": 100}}},
        {"id": "os.volume_step", "source": "voice", "label": "Volume up or down", "phrase": "volume {dir}",
         "path": ["Sound"], "exec": f"wpctl set-volume -l 1.0 {vol} 10%{{sign}}", "argv": ["wpctl", "set-volume", "-l", "1.0", vol, "10%{sign}"],
         "safety": "safe", "slots": {"dir": {"type": "string", "enum": ["up", "down"]}}},
        {"id": "os.mute", "source": "voice", "label": "Mute or unmute", "phrase": "{state} the sound", "path": ["Sound"],
         "exec": f"wpctl set-mute {vol} {{v}}", "argv": ["wpctl", "set-mute", vol, "{v}"], "safety": "safe",
         "slots": {"state": {"type": "string", "enum": ["mute", "unmute"]}}},
        {"id": "os.theme_mode", "source": "voice", "label": "Dark or light mode", "phrase": "switch to {mode} mode",
         "path": ["Appearance"], "exec": "obuntu-theme-set --mode {mode}", "argv": ["obuntu-theme-set", "--mode", "{mode}"],
         "safety": "safe", "slots": {"mode": {"type": "string", "enum": ["dark", "light", "toggle"]}}},
        {"id": "os.theme_set", "source": "cli", "label": "Change theme", "phrase": "use the {theme} theme",
         "path": ["Appearance"], "exec": "obuntu-theme-set {theme}", "argv": ["obuntu-theme-set", "{theme}"],
         "safety": "safe", "slots": {"theme": {"type": "string", "enum": themes}}},
        {"id": "os.radio", "source": "voice", "label": "Wi-Fi or Bluetooth on/off", "phrase": "turn {state} {dev}",
         "path": ["Network"], "exec": "nmcli radio wifi {state} | bluetoothctl power {state}",
         "argv": ["{dev_cmd}", "{state}"], "safety": "safe",
         "slots": {"dev": {"type": "string", "enum": ["wifi", "bluetooth"]}, "state": {"type": "string", "enum": ["on", "off"]}}},
        {"id": "os.brightness", "source": "voice", "label": "Brightness up or down", "phrase": "brightness {dir}",
         "path": ["Display"], "exec": "obuntu-osd brightness {dir}", "argv": ["obuntu-osd", "brightness", "{dir}"],
         "safety": "safe", "slots": {"dir": {"type": "string", "enum": ["up", "down"]}}},
        {"id": "os.media", "source": "voice", "label": "Media control", "phrase": "{cmd} the music", "path": ["Media"],
         "exec": "playerctl {cmd}", "argv": ["playerctl", "{cmd}"], "safety": "safe",
         "slots": {"cmd": {"type": "string", "enum": ["play", "pause", "next", "previous"]}}},
        {"id": "os.panel", "source": "shell", "label": "Open a top-bar panel", "phrase": "open the {section} panel",
         "path": ["Desktop"], "exec": "qs ipc call panel open {section}",
         "argv": ["qs", "-p", "/usr/share/obuntu/quickshell/shell.qml", "ipc", "call", "panel", "open", "{section}"],
         "safety": "safe", "slots": {"section": {"type": "string", "enum": list(PANEL_SECTIONS)}}},
    ]


PANEL_SECTIONS = ("audio", "network", "bluetooth", "power", "display", "perf", "calendar", "voice",
                  "appearance", "tailscale", "share", "security", "session", "titlebars")


def load_all() -> list[dict[str, Any]]:
    actions = load_menu_actions() + load_bind_actions() + load_cli_actions() + slotted_actions()
    seen: set[str] = set()
    uniq = []
    for a in actions:
        if a["id"] in seen:
            continue
        seen.add(a["id"])
        a["schema_version"] = SCHEMA_VERSION
        uniq.append(a)
    return uniq


def intent_output_schema(action_ids: list[str]) -> dict[str, Any]:
    """JSON Schema for the intent / router model's constrained decoding (llama.cpp json_schema / GBNF)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ObuntuIntent",
        "type": "object",
        "additionalProperties": False,
        "required": ["action_id", "slots"],
        "properties": {
            "action_id": {"type": "string", "enum": sorted(action_ids) + ["none"]},
            "slots": {"type": "object", "additionalProperties": {"type": ["string", "integer"]}},
        },
    }
