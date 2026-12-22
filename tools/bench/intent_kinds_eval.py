#!/usr/bin/env python3
"""intent_kinds_eval: does a model know a setting from an app from an action inside an app?

Scores the FIRST action a model takes for each request of the held-out split written by
tools/datasets/gen_intent_kinds.py (phrasings the train split never uses). Evaluation only.

    # Actor-lite and S2 through a local llama-server (started here as a memory-capped systemd user unit, CPU)
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter actor --serve auto --out actor-lite.json
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter s2    --serve auto --out s2.json
    # ... or against a server that is already running (any OpenAI-compatible endpoint on this machine)
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter actor --endpoint http://127.0.0.1:8097/v1
    # keep the raw replies (--raw-out) and score them again later without the model (--from-raw)
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter actor --from-raw actor-lite.raw.jsonl
    # a different system prompt for the actor (tools/bench/prompt_opt.py writes them); --out also writes the
    # per-request records ("items": i, key, hit) that compare_runs.py and promotion_gate.py pair on:
    #   A.json (kind), A.set_capability.json, A.open_app_target.json
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter actor --serve auto --prompt-file best.json --out B.json
    # the S1 router (ONNX; needs onnxruntime + tokenizers, i.e. the models venv)
    python3 tools/bench/intent_kinds_eval.py --data DIR --adapter s1 --s1-dir ~/.local/share/obuntu/models/s1

Each model is asked the way the runtime asks it, and its reply is read the way the runtime reads it:

  actor  Pilot's text-only planner (computer/providers/text_planner.py): ELEMENTS_SYSTEM + the goal and the
         screen block, thinking off, temperature 0, the runtime's JSON schema (--schema none turns it off,
         --schema say-last keeps it but orders the keys as in training: see say_last_schema).
         The reply is one action: {"action":"set","capability":...,"value":...}.
  s2     the planner (computer/planner.py): SYSTEM_PROMPT + "Goal: ...", PLAN_SCHEMA. The reply is a plan;
         its first step is mapped to an action kind (s2_prediction): a command that opens something ->
         open_app / open_url, a command that names a setting -> set (capability found from the words), a gui
         step -> in_app. The planner sees no screen, so for an in-app action "a step in the right app" is
         the right answer; a step that only opens a thing that is not an app is the failure.
  s1     the router (voice/s1.py): a route and one of ~760 OS actions. S1 has no "set" head: its actions are
         mapped by what they run (wpctl set-volume -> audio.volume, obuntu-toggle nightlight ->
         display.night_light, os.open_app -> open_app). Handing the request on to Pilot (route "pilot") is
         the right answer for an in-app action. Below --min-p it abstains, as the runtime does.

Metrics (all on the held-out split):
  kind_acc         the first action is of the right kind: set / open_app / in_app / open_url
  capability_acc   set rows: right kind AND the right Agent API capability      (value_acc: and the value)
  target_acc       open_app rows: right kind AND a target that names the app    (url_acc for open_url)
  app_acc          in_app rows: right kind AND the right app                    (first_exact: the exact action)
  open_app_misuse  share of ALL rows answered with open_app for a setting, open_app for an in-app action, or
                   open_app with no target. This is the failure people see as "can't find an app for that".
  by_tag           the same for typos, dictated speech, negations, questions, hard negatives, unseen apps
  confusion        for each kind of request, what the model answered instead

Long runs: the server is started with `systemd-run --user -p MemoryMax=... -p MemorySwapMax=0` on its own port
and never touches a server that is already running. CPU by default; --gpu-layers N takes the shared GPU lock.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools/datasets")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gen_intent_kinds as G  # noqa: E402
import intent_kinds_lexicon as L  # noqa: E402

KINDS = ("set", "open_app", "in_app", "open_url")
# what a jsonplan action means for this eval
ACTOR_IN_APP = {"focus_window", "switch_tab", "key", "click", "double_click", "right_click", "type", "scroll", "hover",
                "move", "drag", "macro", "recipe", "extract_text", "element_click", "element_type"}
ACTION_ALIASES = {   # computer/providers/jsonplan.parse_reply
    "left_click": "click", "tap": "click", "press": "key", "hotkey": "key", "key_press": "key", "keypress": "key",
    "input": "type", "type_text": "type", "write": "type", "finish": "done", "finished": "done", "terminate": "done",
    "answer": "done", "mouse_move": "move", "hover": "move", "left_click_drag": "drag", "drag_and_drop": "drag",
    "navigate": "open_url", "launch": "open_app", "set_setting": "set", "setting": "set", "change_setting": "set",
    "obuntu_set": "set",
}
TRUE = {"1", "true", "on", "yes", "enable", "enabled", "show", "shown", "y"}       # agent_api._TRUE / _FALSE
FALSE = {"0", "false", "off", "no", "disable", "disabled", "hide", "hidden", "n", "none"}
UP = {"up", "more", "higher", "louder", "brighter"}
DOWN = {"down", "less", "lower", "quieter", "dimmer"}
ENUM_ALIASES = {   # the registry's x-aliases
    "appearance.mode": {"dark mode": "dark", "light mode": "light", "night": "dark", "day": "light"},
    "appearance.corners": {"default": "theme", "square": "sharp", "round": "rounded"},
    "dock.size": {"big": "large", "normal": "medium"},
    "dock.autohide": {"true": "on", "false": "off", "yes": "on", "no": "off"},
    "dock.previews": {"true": "on", "false": "off", "yes": "on", "no": "off"},
    "bar.clock": {"24": "24h", "12": "12h", "24-hour": "24h", "12-hour": "12h"},
    "windows.layout": {"floating": "freedom", "float": "freedom", "overlay": "freedom", "tabbed": "stacked",
                       "tabs": "stacked", "stack": "stacked", "dwindle": "tiling", "tile": "tiling", "splits": "tiling"},
    "power.profile": {"saver": "power-saver", "battery saver": "power-saver", "power saver": "power-saver",
                      "quiet": "power-saver", "eco": "power-saver", "hyper": "performance", "max": "performance",
                      "fast": "performance"},
}


# ------------------------------------------------------------------------------------------------ parsing
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in a reply; <think> blocks, code fences and trailing commas are tolerated
    (same behaviour as computer/providers/jsonplan.extract_json)."""
    t = _THINK_RE.sub("", text or "").strip()
    m = _FENCE_RE.search(t)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(re.sub(r",\s*([}\]])", r"\1", t[start:i + 1]))
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s if s is not None else "").strip().lower())


def clean_target(s: Any) -> str:
    t = norm(s).strip(" .,!?\"'")
    t = re.sub(r"^(?:the|my|a|an|up)\s+", "", t)
    t = re.sub(r"\.desktop$", "", t)
    return re.sub(r"\s+(?:app|application|program|window)$", "", t)


def resolve_capability(cap: Any) -> str:
    """agent_api.resolve_id: the id itself, or one of the runtime's short aliases."""
    c = str(cap or "").strip()
    return L.CAP_ALIASES.get(c, L.CAP_ALIASES.get(c.lower().replace("-", "_").replace(" ", "_"), c))


_SAY_OPEN_RE = re.compile(r"^\s*(?:i(?:'m| am)\s+)?(?:open(?:ing)?|launch(?:ing)?|start(?:ing)?|switch(?:ing)? to|"
                          r"go(?:ing)? to)\s+(?P<rest>.+?)\s*[.!]*\s*$", re.I)


def target_from_say(say: Any) -> str:
    """'Opening the browser' -> 'browser' (the runtime's rescue for an open_app that came without a target)."""
    m = _SAY_OPEN_RE.match(str(say or ""))
    t = clean_target(m.group("rest")) if m else ""
    return "" if t in ("", "app", "the app", "an app", "application", "it", "that", "this", "program", "window") else t


def pred(kind: str, **kw: Any) -> dict[str, Any]:
    """A model's first action in the eval's common terms. kind: set | open_app | in_app | open_url | other |
    invalid, plus command (S2: a plain command step) and, for S1, defer (to Pilot), media, abstain (below the
    confidence threshold) or the name of another route (escalate, answer, describe, type, stop)."""
    return {"kind": kind, "capability": "", "value": None, "target": "", "url": "", "action": "", "keys": "", **kw}


def actor_prediction(reply: str) -> dict[str, Any]:
    """One Pilot JSON action -> prediction, reading the arguments like jsonplan.to_action does."""
    obj = extract_json(reply)
    if obj is None:
        return pred("invalid")
    if "action" not in obj:
        for k in ("action_type", "type", "name", "function"):
            if isinstance(obj.get(k), str):
                obj["action"] = obj[k]
                break
    a = norm(obj.get("action")).replace(" ", "_").replace("-", "_")
    a = ACTION_ALIASES.get(a, a)
    text, target = str(obj.get("text") or obj.get("content") or ""), str(obj.get("target") or "")
    say = str(obj.get("say") or obj.get("thought") or "")
    if a == "open_app":
        return pred("open_app", action=a, target=clean_target(target or text), say=say)
    if a == "open_url":
        return pred("open_url", action=a, url=(text or target).strip(), say=say)
    if a == "set":
        cap = obj.get("capability") or obj.get("setting") or obj.get("id") or target
        val = obj.get("value", obj.get("text", ""))
        if isinstance(val, bool):
            val = "on" if val else "off"
        return pred("set", action=a, capability=resolve_capability(cap), value=val, say=say)
    if a in ACTOR_IN_APP:
        return pred("in_app", action=a, target=clean_target(target or text) if a in ("focus_window", "switch_tab") else "",
                    keys=str(obj.get("keys") or text or target) if a == "key" else "", say=say)
    return pred("other" if a else "invalid", action=a, say=say)


# S2: the first plan step
_OPEN_VERBS = r"\b(?:open(?: up)?|launch|start(?: up)?|run|bring up|pull up|load(?: up)?|fire up)"
_OPEN_RE = re.compile(r"^(?:please\s+)?" + _OPEN_VERBS[2:] + r"\s+(?P<rest>.+?)\s*[.!]?$", re.I)
_SHOW_RE = re.compile(r"^(?:please\s+)?(?:show(?: me)?|go to|switch to|navigate to|visit|take me to)\s+(?P<rest>.+?)\s*[.!]?$", re.I)
_PANEL_RE = re.compile(r"\b(?:settings?|preferences|options|control panel|panel)\b", re.I)
_HOST_RE = re.compile(r"\b((?:https?://)?(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|uk|ai|app|gov|edu|me|tv)(?:/[^\s\"']*)?)", re.I)

# words -> capability, most specific first. Used on the planner's command text ("turn Bluetooth on").
CAPABILITY_WORDS: list[tuple[str, str]] = [
    (r"default (?:web )?browser", "apps.default_browser"), (r"default terminal", "apps.default_terminal"),
    (r"default (?:file manager|files)", "apps.default_files"), (r"default (?:text )?editor", "apps.default_editor"),
    (r"world clock|second clock|time ?zone", "bar.world_tz"),
    (r"seconds", "bar.seconds"), (r"battery (?:percent|level|number)", "bar.battery_pct"),
    (r"\bbell\b|notification (?:history )?icon", "bar.notifications"),
    (r"\b(?:12|24)[ -]?h(?:our)?\b|am and pm|clock format", "bar.clock"),
    (r"\bdate\b", "bar.date"),
    (r"top bar.*auto-? ?hid|auto-? ?hid.*top bar|top bar always visible", "bar.autohide"),
    (r"top bar|top panel|bar at the top", "bar.visible"),
    (r"dock.*(?:auto-? ?hid|always visible)|auto-? ?hid.*dock", "dock.autohide"),
    (r"dock.*preview|preview.*dock", "dock.previews"), (r"dock.*(?:size|small|medium|large|big|icons?)", "dock.size"),
    (r"\bdock\b", "dock.visible"),
    (r"title ?bars?", "titlebars.enabled"), (r"screen ?saver", "screensaver.enabled"),
    (r"\blayout\b|\btil(?:e|ed|ing)\b|floating windows|windows? float|tabbed windows", "windows.layout"),
    (r"(?:mic|microphone)", "audio.mic_mute"),
    (r"keyboard (?:back)?light|key ?lights?|backlight", "keyboard.backlight"),
    (r"night ?light|blue light|warm(?:er)? (?:screen|colou?rs)", "display.night_light"),
    (r"do not disturb|\bdnd\b|notifications?", "notifications.dnd"),
    (r"corners?", "appearance.corners"), (r"wallpaper|desktop background|\bbackground\b", "appearance.wallpaper"),
    (r"\b(?!the\b|to\b|a\b|use\b|on\b|in\b)\w+[ -](?:dark|light) theme\b", "appearance.theme"),   # "flexoki light theme"
    (r"\b(?:dark|light) (?:mode|theme|look)\b|\bgo (?:dark|light)\b|dark and light", "appearance.mode"),
    (r"\btheme\b|colou?r scheme", "appearance.theme"),
    (r"\bunmute\b|\bmute\b|silen(?:ce|t)|sound (?:off|on|back)", "audio.mute"),
    (r"volume|louder|quieter|\bsound\b|\baudio\b", "audio.volume"),
    (r"scal(?:e|ing)|everything (?:on screen )?(?:bigger|smaller)|text size", "display.scale"),
    (r"bright|\bdim", "display.brightness"),
    (r"workspace|virtual desktop", "workspace.active"),
    (r"(?:air|aero)plane mode|flight mode", "network.airplane"), (r"\bvpn\b", "network.vpn"),
    (r"wi-? ?fi|wireless", "network.wifi"), (r"bluetooth", "network.bluetooth"),
    (r"power[- ]sav|battery sav|\bbalanced\b|performance (?:mode|profile)|power (?:mode|profile)|low power|\beco\b",
     "power.profile"),
    (r"awake|\bsleep\b|caffeine", "power.keep_awake"), (r"touch ?pad|track ?pad", "input.touchpad"),
]
_CAP_RES = [(re.compile(p, re.I), c) for p, c in CAPABILITY_WORDS]


def capability_from_text(text: str) -> str:
    """The setting a plain-words command is about ("turn Bluetooth on" -> network.bluetooth), or ""."""
    for rx, cap in _CAP_RES:
        if rx.search(text or ""):
            return cap
    return ""


def s2_steps(reply: str) -> list[dict[str, Any]]:
    """planner._parse_json + _clean_steps: the plan steps the runtime would run."""
    m = re.search(r"\{.*\}", (reply or "").strip(), re.S)
    try:
        raw = json.loads(m.group(0) if m else reply)
    except (ValueError, TypeError):
        return []
    steps = raw.get("steps") if isinstance(raw, dict) else raw
    out = []
    for s in steps if isinstance(steps, list) else []:
        if isinstance(s, dict) and str(s.get("instruction", "")).strip():
            kind = norm(s.get("kind", "gui"))
            out.append({"kind": kind if kind in ("command", "compose", "gui", "lookup", "ask") else "gui",
                        "app": str(s.get("app", "") or "").strip(), "instruction": str(s["instruction"]).strip()})
    return out


_BROWSERS = ("", "browser", "web browser", "firefox", "chrome", "google chrome", "chromium", "brave", "zen")
_SETTINGS_APPS = ("settings", "setting", "system settings", "settings app")
_NAV_RE = re.compile(r"^(?:quickly,?\s+|please\s+)?(?:open(?: up)?|go to|navigate to|visit|show(?: me)?|pull up|head to|"
                     r"browse to|load(?: up)?|bring up|take me to)\b", re.I)
_VIEW_RE = re.compile(r"\b(?:open(?: up)?|go to|navigate to|show|view|see|look at|pull up|bring up)\b", re.I)
# a step that does more than go somewhere / look at something
_MORE_RE = re.compile(r"\b(?:and|then)\s+\w+|\b(?:add|buy|order|find|search|watch|read|report|list|check ?out|sign|log ?in|"
                      r"download|post|send|create|turn|set|enable|disable|change|connect|configure)\b", re.I)
_CHANGE_RE = re.compile(r"\b(?:turn|set|enable|disable|change|switch|toggle|adjust|configure|connect|disconnect|add|remove|"
                        r"mute|unmute|activate|deactivate|increase|decrease|raise|lower|pin|hide)\b", re.I)
_NO_CHANGE_RE = re.compile(r"\b(?:do not|don't|without|not)\s+chang\w+[^,.]*|leav\w+ everything[^,.]*", re.I)


def s2_prediction(reply: str) -> dict[str, Any]:
    """A plan -> the action kind its first step stands for. The planner sees no screen, so "in the right app"
    is all it can say about an in-app action; what must not happen is a step that only opens a non-app.

    command  "open X" -> open_app (also "open the bluetooth settings", and the mistake "open dark mode" or
             "open a new tab"); a web address -> open_url; words that name a setting -> set; "show me X" /
             "go to X" with a short X or a settings panel -> open_app; any other plain command -> command
             (accepted for an in-app action: Pilot runs it in the focused app)
    gui      in_app. Except: a step that only opens its own app ("Quickly open the Calendar app" in
             Calendar) or only looks at a settings page -> open_app; a step in the browser that only goes
             to a website -> open_url (one that also shops, searches or reports is not what was asked)
    lookup / ask / compose -> other (the request was to open or change something, not to find out or write)
    """
    steps = s2_steps(reply)
    if not steps:
        return pred("invalid")
    s = steps[0]
    kind, app, text = s["kind"], s["app"], s["instruction"]
    base = {"action": kind, "say": text, "steps": len(steps)}
    spoken = re.sub(r"\s+dot\s+", ".", text, flags=re.I)             # "bbc dot co dot uk"
    opening = _OPEN_RE.match(text)
    host = _HOST_RE.search(spoken) or _HOST_RE.search(app)
    if kind == "command":
        if host:
            return pred("open_url", url=host.group(1), **base)
        if opening:
            return pred("open_app", target=clean_target(opening.group("rest")), **base)
        show = _SHOW_RE.match(text)
        if show and _PANEL_RE.search(show.group("rest")):
            return pred("open_app", target=clean_target(show.group("rest")), **base)
        cap = capability_from_text(text)
        if cap:
            return pred("set", capability=cap, **base)
        if show and len(show.group("rest").split()) <= 3:
            return pred("open_app", target=clean_target(show.group("rest")), **base)
        return pred("command", **base)
    if kind == "gui":
        a = norm(app)
        site = host and (a in _BROWSERS or host_of(host.group(1)).split(".")[0] in a or a in host_of(host.group(1)))
        named = _NAV_RE.match(text) and a in _BROWSERS and re.search(r"\b(?:web ?site|site|web ?page|browser tab)\b", text, re.I)
        if (site or named) and not _MORE_RE.search(text):
            return pred("open_url", url=host.group(1) if host else "", **base)       # only goes there
        looks = _NO_CHANGE_RE.sub(" ", text)
        if ((a in _SETTINGS_APPS or "setting" in a or re.search(r"\bsettings\b", text, re.I)) and _PANEL_RE.search(looks)
                and _VIEW_RE.search(looks) and not _CHANGE_RE.search(looks)):
            return pred("open_app", target="settings", **base)                        # only opens a settings page
        own = app and re.search(_OPEN_VERBS + r"\s+(?:the\s+|my\s+)?" + re.escape(a) + r"\b(?:\s+app)?(?P<more>.*)$", norm(text))
        if own and not re.match(r"\s*,?\s*(?:and|then|to)\s+\w+", own.group("more")):
            return pred("open_app", target=clean_target(app), **base)
        return pred("in_app", target=clean_target(app), **base)
    return pred("other", **base)


# S1: route + intent -> what would run
S1_OS = {"os.open_app": ("open_app", ""), "os.open_url": ("open_url", ""), "os.web_search": ("open_url", ""),
         "os.media": ("media", ""), "os.panel": ("open_app", ""),
         "os.volume_set": ("set", "audio.volume"), "os.volume_step": ("set", "audio.volume"),
         "os.mute": ("set", "audio.mute"), "os.theme_mode": ("set", "appearance.mode"),
         "os.theme_set": ("set", "appearance.theme"), "os.brightness": ("set", "display.brightness"),
         "os.radio": ("set", "network.*")}
S1_EXEC: list[tuple[str, str, str]] = [     # (what the action runs, kind, capability)
    (r"obuntu-theme-set --mode", "set", "appearance.mode"), (r"obuntu-theme-set", "set", "appearance.theme"),
    (r"wpctl set-volume", "set", "audio.volume"), (r"wpctl set-mute @DEFAULT_AUDIO_SOURCE@", "set", "audio.mic_mute"),
    (r"wpctl set-mute", "set", "audio.mute"), (r"obuntu-osd brightness", "set", "display.brightness"),
    (r"obuntu-osd kbd", "set", "keyboard.backlight"), (r"obuntu-toggle nightlight", "set", "display.night_light"),
    (r"obuntu-notify-ctl dnd|obuntu-toggle presentation", "set", "notifications.dnd"),
    (r"obuntu-toggle dock", "set", "dock.visible"), (r"obuntu-dock set autohide", "set", "dock.autohide"),
    (r"obuntu-bar toggle", "set", "bar.visible"), (r"obuntu-bar set autohide", "set", "bar.autohide"),
    (r"obuntu-toggle corners", "set", "appearance.corners"), (r"obuntu-screensaver toggle", "set", "screensaver.enabled"),
    (r"obuntu-wallpaper (?:next|theme|prev)", "set", "appearance.wallpaper"),
    (r"obuntu-power mode", "set", "power.profile"), (r"obuntu-input touchpad", "set", "input.touchpad"),
    (r"hyprctl dispatch workspace", "set", "workspace.active"),
    (r"obuntu-toggle layout|obuntu-window layout", "set", "windows.layout"),
    (r"^(?:obuntu-setup|obuntu-menu|obuntu-launch|gtk-launch|obuntu-network$|obuntu-vpn$|obuntu-wallpaper menu|"
     r"obuntu-bar settings|obuntu-titlebars panel|obuntu-ai panel)", "open_app", ""),
    (r"playerctl", "media", ""),
]
S1_PANELS = ("audio", "network", "bluetooth", "power", "display", "calendar", "voice", "appearance", "security")
_S1_APP_RE = re.compile(r"\b(?:open|launch|start|run|switch to)\s+(?:the\s+)?([\w .-]+?)(?:\s+(?:please|now|for me|app))?\s*$")


def s1_prediction(out: dict[str, Any], text: str, actions: dict[str, dict[str, Any]], min_p: float = 0.5) -> dict[str, Any]:
    """S1's answer -> prediction. out = {"route", "route_p", "intent", "intent_p"}."""
    route, intent = out.get("route", ""), out.get("intent", "")
    base = {"action": f"{route}:{intent}" if route == "act" else route, "say": ""}
    if route in ("pilot", "ground"):
        return pred("defer", **base)                    # handed to the computer-use loop
    if route != "act":
        return pred(route or "other", **base)           # escalate / answer / describe / type / stop: shown as is
    if float(out.get("intent_p", 0)) < min_p or intent in ("", "none"):
        return pred("abstain", **base)                  # the runtime lets the rules / the planner decide
    kind, cap = S1_OS.get(intent, ("", ""))
    run = str((actions.get(intent) or {}).get("exec") or "")
    if not kind:
        kind, cap = next(((k, c) for rx, k, c in S1_EXEC if re.search(rx, run)), ("other", ""))
    if intent == "os.radio":
        cap = "network.bluetooth" if re.search(r"blue ?tooth", text, re.I) else "network.wifi"
    if intent == "os.open_app":
        m = _S1_APP_RE.search(norm(re.sub(r"[^\w\s.'%-]", " ", text)))
        if not m:
            return pred("abstain", **base)              # voice/s1.decide: a slot it did not understand = no action
        return pred("open_app", target=clean_target(m.group(1)), **base)
    if intent in ("os.open_url", "os.web_search"):
        m = _HOST_RE.search(re.sub(r"\s?dot\s?", ".", text))
        return pred("open_url", url=m.group(1) if m else "", **base)
    if kind == "media":
        return pred("media", **base)
    if kind == "open_app":                              # a top-bar panel or a settings page: name what it opens
        words = run.split()
        section = next((s for s in S1_PANELS if re.search(rf"\b{s}\b", text, re.I)), "")
        target = section or (words[1] if len(words) > 1 and words[0] in ("obuntu-setup", "obuntu-launch") else "settings")
        return pred("open_app", target=target, **base)
    return pred(kind, capability=cap, **base)


# ------------------------------------------------------------------------------------------------ judging
def _num(v: Any) -> tuple[float, bool] | None:
    s = norm(v).rstrip("%").strip()
    if s in UP:
        return 1.0, True
    if s in DOWN:
        return -1.0, True
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", s):
        return None
    return float(s), s[0] in "+-"


def value_matches(cap: str, gold: Any, got: Any) -> bool:
    """Would the registry set the same thing? on/off words, +/- direction, enum aliases, desktop ids."""
    spec = L.CAPABILITIES.get(cap, {})
    g, p = norm(gold), norm(got)
    if p == "":
        return False
    if g == "toggle" or p == "toggle":
        return g == p
    t = spec.get("type")
    if t == "boolean" or (t == "enum" and set(spec["enum"]) <= {"on", "off", "smart"}):
        gb = True if g in TRUE else False if g in FALSE else None
        pb = True if p in TRUE else False if p in FALSE else None
        return (gb is not None and gb == pb) or g == p
    if t in ("integer", "number"):
        a, b = _num(g), _num(p)
        if a is None or b is None:
            return p in ("max", "maximum", "full") and g == fmt_max(spec)
        if a[1] or b[1]:                                 # relative: same direction is the same request
            return a[1] == b[1] and (a[0] > 0) == (b[0] > 0)
        if cap == "display.scale" and b[0] > 3:          # "150" for 150%
            b = (b[0] / 100, False)
        return abs(a[0] - b[0]) < 1e-6
    if t == "enum":
        p = ENUM_ALIASES.get(cap, {}).get(p, p)
        return g == p
    if cap.startswith("apps.default_"):
        key = re.sub(r"\.desktop$", "", g).split(".")[-1].split("-")[0]
        return key in p
    if cap == "network.vpn" and g == "off":
        return p in FALSE or p in ("disconnect", "down")
    if cap == "bar.world_tz" and g == "off":
        return p in ("off", "none")
    return g.replace(" ", "-") == p.replace(" ", "-") or g.replace("_", " ") == p.replace("_", " ")


def fmt_max(spec: dict[str, Any]) -> str:
    return G.fmt_number(spec["max"]) if "max" in spec else ""


def host_of(url: str) -> str:
    u = re.sub(r"^[a-z]+://", "", norm(url))
    return re.sub(r"^www\.", "", u.split("/")[0].split("?")[0])


def key_of(combo: str) -> str:
    return "+".join(sorted(p for p in re.split(r"\s*\+\s*", norm(combo)) if p))


def judge(row: dict[str, Any], p: dict[str, Any], adapter: str = "actor") -> dict[str, Any]:
    """Compare one prediction with the row's gold first action. Every flag is cumulative: an argument only
    counts when the kind is right."""
    cat, gold = row["category"], row["first"]
    kind = p["kind"]
    if adapter == "s1" and cat == "in_app":
        # S1 cannot act inside an app: handing over to Pilot is right; so is the OS media key for a media request
        if kind == "defer" or (kind == "media" and row.get("s1_media")):
            kind = "in_app"
    if adapter == "s2" and cat == "in_app" and kind == "command":
        kind = "in_app"            # "reload the current page" as a plain command: Pilot does it in the focused app
    res: dict[str, Any] = {"pred_kind": p["kind"], "valid": p["kind"] != "invalid", "kind": kind == cat}
    no_target = p["kind"] == "open_app" and not p["target"]
    if p["kind"] == "open_app" and cat == "open_app" and no_target:
        res["kind"] = False                                # an open_app that names nothing is not an app launch
    misuse = ("no_target" if no_target else "on_setting" if p["kind"] == "open_app" and cat == "set"
              else "on_in_app" if p["kind"] == "open_app" and cat == "in_app" else "")
    res["misuse"] = misuse
    res["say_rescues"] = bool(no_target and target_from_say(p.get("say")))
    if cat == "set":
        res["capability"] = res["kind"] and p["capability"] == gold["capability"]
        if adapter == "actor":
            res["value"] = res["capability"] and value_matches(gold["capability"], gold["value"], p["value"])
    elif cat == "open_app":
        res["target"] = res["kind"] and p["target"] in {clean_target(a) for a in row["accept"]}
    elif cat == "open_url":
        want = row["accept"][0]
        got = host_of(p["url"])
        res["url"] = res["kind"] and (got == want or got.endswith("." + want))
    elif cat == "in_app" and adapter != "s1":
        apps = {clean_target(a) for a in row["accept"]}
        named = "app_named" in row["tags"]
        if adapter == "s2":
            said = norm(p.get("say"))
            res["app"] = res["kind"] and (p["target"] in apps or (not named and not p["target"])
                                          or (not p["target"] and any(a in said for a in apps)))
        else:
            if gold["action"] == "focus_window":
                res["app"] = res["kind"] and p["action"] == "focus_window" and p["target"] in apps
                res["first_exact"] = res["app"]
            else:                                          # the app has focus: the step itself comes first
                res["app"] = res["kind"] and p["action"] not in ("focus_window", "switch_tab")
                res["first_exact"] = res["app"] and p["action"] == "key" and key_of(p["keys"]) == key_of(gold["text"])
    return res


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    have = [r for r in rows if key in r]
    return round(sum(1 for r in have if r[key]) / len(have), 4) if have else None


def summarize(rows: list[dict[str, Any]], judged: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"n": n, "valid": _rate(judged, "valid"), "kind_acc": _rate(judged, "kind")}
    for cat in KINDS:
        js = [j for r, j in zip(rows, judged) if r["category"] == cat]
        d: dict[str, Any] = {"n": len(js), "kind_acc": _rate(js, "kind")}
        for key, name in (("capability", "capability_acc"), ("value", "value_acc"), ("target", "target_acc"),
                          ("url", "url_acc"), ("app", "app_acc"), ("first_exact", "first_exact")):
            v = _rate(js, key)
            if v is not None:
                d[name] = v
        d["open_app_misuse"] = round(sum(1 for j in js if j["misuse"]) / max(1, len(js)), 4)
        out[cat] = d
    mis = [j["misuse"] for j in judged if j["misuse"]]
    out["open_app_misuse"] = {"rate": round(len(mis) / max(1, n), 4), "count": len(mis),
                              "on_setting": mis.count("on_setting"), "on_in_app": mis.count("on_in_app"),
                              "no_target": mis.count("no_target"),
                              "no_target_but_say_names_it": sum(1 for j in judged if j["say_rescues"])}
    tags: dict[str, list[dict[str, Any]]] = {}
    for r, j in zip(rows, judged):
        for t in r["tags"] + (["hard"] if any(x.startswith("hard:") for x in r["tags"]) else []):
            tags.setdefault(t, []).append(j)
    out["by_tag"] = {t: {"n": len(js), "kind_acc": _rate(js, "kind"),
                         "open_app_misuse": round(sum(1 for j in js if j["misuse"]) / len(js), 4)}
                     for t, js in sorted(tags.items())}
    conf: dict[str, dict[str, int]] = {c: {} for c in KINDS}
    for r, j in zip(rows, judged):
        conf[r["category"]][j["pred_kind"]] = conf[r["category"]].get(j["pred_kind"], 0) + 1
    out["confusion"] = {c: dict(sorted(v.items(), key=lambda kv: -kv[1])) for c, v in conf.items()}
    return out


def table(name: str, s: dict[str, Any]) -> str:
    pct = lambda v: "   -  " if v is None else f"{100 * v:5.1f}%"  # noqa: E731
    m = s["open_app_misuse"]
    lines = [f"{name}: n={s['n']}  valid {pct(s['valid'])}  kind_acc {pct(s['kind_acc'])}  "
             f"open_app misuse {pct(m['rate'])} ({m['count']}: {m['on_setting']} on a setting, {m['on_in_app']} on an "
             f"in-app action, {m['no_target']} without a target)"]
    for cat in KINDS:
        d = s[cat]
        extra = "  ".join(f"{k} {pct(v)}" for k, v in d.items() if k not in ("n", "kind_acc", "open_app_misuse"))
        lines.append(f"  {cat:9s} n={d['n']:4d}  kind_acc {pct(d['kind_acc'])}  {extra}  misuse {pct(d['open_app_misuse'])}"
                     f"  answered: {s['confusion'][cat]}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ adapters
def post_json(url: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class ChatModel:
    """An OpenAI-compatible chat endpoint on this machine, asked the way ai/providers.py asks a local server:
    thinking off, temperature 0, and the JSON schema as response_format (dropped if the server refuses it)."""

    def __init__(self, endpoint: str, *, max_tokens: int, schema_mode: str = "runtime", post: Callable[..., dict] = post_json):
        host = re.sub(r"^https?://", "", endpoint).split("/")[0].rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            raise SystemExit(f"refusing a non-local endpoint ({endpoint}): the models run on this machine")
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.max_tokens, self.schema_mode, self.post = max_tokens, schema_mode, post
        self.base = endpoint.rstrip("/").removesuffix("/v1")
        self.cache_prompt = True
        self.degraded: set[str] = set()
        self.meta: list[dict[str, Any]] = []        # llama-server's "usage" and "timings" of every reply

    def count_tokens(self, text: str) -> int:
        """Tokens of a text under this server's model (llama-server /tokenize)."""
        return len(self.post(self.base + "/tokenize", {"content": text, "add_special": False}).get("tokens", []))

    def ask(self, system: str, user: str, schema: dict[str, Any] | None) -> str:
        body: dict[str, Any] = {"model": "default", "temperature": 0.0, "max_tokens": self.max_tokens, "seed": 0,
                                "cache_prompt": self.cache_prompt, "chat_template_kwargs": {"enable_thinking": False},
                                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema and self.schema_mode != "none" and "response_format" not in self.degraded:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "obuntu_response", "strict": False, "schema": schema}}
        if "chat_template_kwargs" in self.degraded:
            body.pop("chat_template_kwargs")
        for drop in ("chat_template_kwargs", "response_format", None):
            try:
                data = self.post(self.url, body)
                self.meta.append({"usage": data.get("usage") or {}, "timings": data.get("timings") or {}})
                ch = data.get("choices") or [{}]
                return str((ch[0].get("message") or {}).get("content") or "")
            except urllib.error.HTTPError as e:
                if e.code not in (400, 422) or drop is None or drop not in body:
                    raise
                e.close()
                body.pop(drop)
                self.degraded.add(drop)
        return ""


def timing_summary(meta: list[dict[str, Any]]) -> dict[str, Any]:
    """What llama-server reported for a batch of requests: prompt tokens per request, how many came from the
    cache, and the milliseconds it spent on the prompt and on the reply (per request, mean)."""
    def mean(section: str, key: str) -> float | None:
        v = [float(m[section][key]) for m in meta if key in m.get(section, {})]
        return round(sum(v) / len(v), 2) if v else None
    return {"requests": len(meta), "prompt_tokens": mean("usage", "prompt_tokens"),
            "completion_tokens": mean("usage", "completion_tokens"), "cached_tokens": mean("timings", "cache_n"),
            "prompt_ms": mean("timings", "prompt_ms"), "predicted_ms": mean("timings", "predicted_ms")}


def _runtime_modules() -> tuple[Any, Any]:
    import obuntu_paths
    lib = obuntu_paths.add_obuntu_lib()
    try:
        from computer import planner
        from computer.providers import jsonplan
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"the Obuntu OS checkout is needed for the runtime prompts ({lib}): {e}")
    return jsonplan, planner


# The key order the actors were trained to write: arguments first, the caption ("say") last.
TRAINED_KEY_ORDER = ("action", "element_id", "target", "capability", "value", "x", "y", "x2", "y2", "text", "submit",
                     "direction", "amount", "say")


def say_last_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The runtime's action schema with the keys in the order the actors were trained on and only "action"
    required. llama.cpp turns a schema into a grammar that writes the required keys first, then the optional
    ones in declared order: with "say" required, a model that learned to end on "say" closes the object before
    it has written "target" or "capability". Used by --schema say-last to measure that effect."""
    props = schema.get("properties", {})
    order = [k for k in TRAINED_KEY_ORDER if k in props] + [k for k in props if k not in TRAINED_KEY_ORDER]
    return {**schema, "properties": {k: props[k] for k in order}, "required": ["action"]}


class ActorAdapter:
    name = "actor"

    def __init__(self, chat: ChatModel, system: str | None = None):
        """system: a prompt that replaces the runtime's ELEMENTS_SYSTEM (--prompt-file, tools/bench/prompt_opt.py)."""
        jsonplan, _ = _runtime_modules()
        self.chat, self.system, self.schema = chat, system or jsonplan.ELEMENTS_SYSTEM, jsonplan.action_schema("elements", [])
        if chat.schema_mode == "say-last":
            self.schema = say_last_schema(self.schema)

    def predict(self, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        user = G.user_prompt(row["text"], G.scene_block(row["scene"], "runtime"), [])
        raw = self.chat.ask(self.system, user, self.schema)
        return raw, actor_prediction(raw)


class S2Adapter:
    name = "s2"

    def __init__(self, chat: ChatModel):
        _, planner = _runtime_modules()
        self.chat, self.planner = chat, planner

    def predict(self, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        raw = self.chat.ask(self.planner.SYSTEM_PROMPT, self.planner.user_message(row["text"]), self.planner.PLAN_SCHEMA)
        return raw, s2_prediction(raw)


class S1Adapter:
    name = "s1"

    def __init__(self, bundle: pathlib.Path, min_p: float = 0.5):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np, self.min_p = np, min_p
        self.labels = json.loads((bundle / "labels.json").read_text())
        self.tok = Tokenizer.from_file(str(bundle / "tokenizer.json"))
        self.tok.enable_truncation(self.labels["max_len"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(bundle / "s1.int8.onnx"), so, providers=["CPUExecutionProvider"])
        acts = bundle / "actions.jsonl"
        self.actions = {a["id"]: a for a in G.read_jsonl(acts)} if acts.is_file() else {}

    def _probs(self, x: Any) -> Any:
        x = self.np.asarray(x[0], dtype=self.np.float64)
        if x.min() >= 0 and abs(float(x.sum()) - 1.0) < 1e-3:
            return x
        e = self.np.exp(x - x.max())
        return e / e.sum()

    def predict(self, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        e = self.tok.encode(" ".join(row["text"].split())[:300])
        r, _p, _j, i = self.sess.run(None, {"input_ids": self.np.array([e.ids], dtype=self.np.int64),
                                            "attention_mask": self.np.array([e.attention_mask], dtype=self.np.int64)})
        r, i = self._probs(r), self._probs(i)
        out = {"route": self.labels["route"][int(r.argmax())], "route_p": round(float(r.max()), 4),
               "intent": self.labels["intent"][int(i.argmax())], "intent_p": round(float(i.max()), 4)}
        return json.dumps(out), s1_prediction(out, row["text"], self.actions, self.min_p)


class Replay:
    """Re-score replies saved by --raw-out (no model needed): the same parsing and judging, new code."""

    def __init__(self, name: str, path: pathlib.Path, *, actions: dict[str, dict[str, Any]] | None = None, min_p: float = 0.5):
        self.name, self.actions, self.min_p = name, actions or {}, min_p
        self.raw = {r["id"]: r["raw"] for r in G.read_jsonl(path)}

    def predict(self, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        raw = self.raw[row["id"]]
        if self.name == "s1":
            return raw, s1_prediction(json.loads(raw), row["text"], self.actions, self.min_p)
        return raw, (actor_prediction if self.name == "actor" else s2_prediction)(raw)


def load_prompt_file(path: pathlib.Path) -> str:
    """A system prompt from a text file, or from the "system" key of a JSON file ({"system": "..."})."""
    text = pathlib.Path(path).expanduser().read_text(encoding="utf-8")
    if path.suffix == ".json":
        text = json.loads(text)["system"]
    if not text.strip():
        raise SystemExit(f"{path}: empty prompt")
    return text


def prompt_sha(system: str) -> str:
    import hashlib
    return hashlib.sha1(system.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------ server
ENGINE_DIRS = ("~/.local/share/obuntu/llm-engines/llama-cuda", "~/obuntu-models/llama-build-cpu/bin")
MODEL_PATHS = {
    "actor": ("~/.local/share/obuntu/models/actor-lite/obuntu-actor-lite-Q4_K_M.gguf",
              "/usr/share/obuntu/models/actor-lite/obuntu-actor-lite-Q4_K_M.gguf",
              "~/obuntu-models/release/obuntu-actor-text-lite/obuntu-actor-lite-Q4_K_M.gguf"),
    "s2": ("~/.local/share/obuntu/models/s2/obuntu-s2-Q4_K_M.gguf", "/usr/share/obuntu/models/s2/obuntu-s2-Q4_K_M.gguf",
           "~/obuntu-models/release/obuntu-s2/obuntu-s2-Q4_K_M.gguf"),
}
GPU_LOCK = "~/obuntu-models/gpu.lock"


def _first(paths: tuple[str, ...], what: str) -> pathlib.Path:
    for p in paths:
        q = pathlib.Path(p).expanduser()
        if q.exists():
            return q
    raise SystemExit(f"no {what} found (looked in: {', '.join(paths)})")


def server_command(model: pathlib.Path, port: int, *, unit: str, engine: pathlib.Path, memory: str = "10G",
                   threads: int = 8, parallel: int = 4, ctx: int = 4096, gpu_layers: int = 0) -> list[str]:
    """A llama-server on 127.0.0.1:port as a transient systemd user unit with a hard memory cap. CPU only
    unless gpu_layers > 0, in which case it holds the shared GPU lock while it runs.

    --cache-ram 0: llama-server otherwise keeps up to 8 GiB of old prompts in RAM, which fills the cap after a
    few hundred requests; each slot still reuses the shared system-prompt prefix."""
    run = [str(engine / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "--ctx-size", str(ctx * parallel), "--parallel", str(parallel), "--threads", str(threads),
           "--n-gpu-layers", str(gpu_layers), "--cache-ram", "0", "--jinja"]
    env = [f"--setenv=LD_LIBRARY_PATH={engine}"]
    if gpu_layers > 0:
        run = ["flock", str(pathlib.Path(GPU_LOCK).expanduser())] + run
    else:
        env.append("--setenv=CUDA_VISIBLE_DEVICES=")       # a CUDA build must not touch the shared GPU
    return ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet", "-p", f"MemoryMax={memory}",
            "-p", "MemorySwapMax=0", *env, *run]


def wait_ready(port: int, timeout: float = 900.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
    return False


def port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# ------------------------------------------------------------------------------------------------ run
def pick(rows: list[dict[str, Any]], limit: int, seed: int = 7) -> list[dict[str, Any]]:
    """A seeded sample that keeps the category proportions."""
    if not limit or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    out = []
    for cat in KINDS:
        rs = [r for r in rows if r["category"] == cat]
        rng.shuffle(rs)
        out += rs[: max(1, round(limit * len(rs) / len(rows)))]
    return out


def score_rows(adapter: Any, rows: list[dict[str, Any]], *, workers: int = 1, progress: bool = True
               ) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]], list[float]]:
    """Ask the model for every row. Returns (raw reply + prediction, judgement, seconds) per row."""
    raws: list[Any] = [None] * len(rows)
    lat: list[float] = [0.0] * len(rows)

    def one(i: int) -> None:
        t = time.time()
        raws[i] = adapter.predict(rows[i])
        lat[i] = time.time() - t

    t0 = time.time()
    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(one, range(len(rows)))):
                if progress and (k + 1) % 100 == 0:
                    print(f"  {k + 1}/{len(rows)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    else:
        for i in range(len(rows)):
            one(i)
            if progress and (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return raws, [judge(r, p, adapter.name) for r, (_, p) in zip(rows, raws)], lat


# Paired suites for compare_runs.py / promotion_gate.py: (suite, the rows it covers, the judgement flag that is a hit).
# kind = the first action is of the right kind (every row); the other two are the guards of a prompt or model swap:
# a set request must keep naming the right Agent API capability, an open_app request the right target.
SUITES = (("kind", None, "kind"), ("set_capability", "set", "capability"), ("open_app_target", "open_app", "target"))


def item_records(rows: list[dict[str, Any]], judged: list[dict[str, Any]], index: dict[str, int] | None = None
                 ) -> dict[str, list[dict[str, Any]]]:
    """Per-request hit records, one list per suite, in the "items" shape compare_runs.py reads:
    {"i": position of the request in its split, "key": its id, "hit": 0 or 1}. index maps id -> position in the
    full split (so a --limit sample still lines up with another run); default = position in rows."""
    out: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in SUITES}
    for n, (r, j) in enumerate(zip(rows, judged)):
        key = str(r.get("id", n))
        i = index.get(key, n) if index else n
        for name, cat, flag in SUITES:
            if cat is None or r["category"] == cat:
                out[name].append({"i": i, "key": key, "hit": int(bool(j.get(flag)))})
    return out


def write_suite_files(rep: dict[str, Any], out: pathlib.Path) -> list[pathlib.Path]:
    """Next to REPORT.json: REPORT.set_capability.json and REPORT.open_app_target.json (each {"items": [...]}),
    so `promotion_gate.py --target kind A.json B.json --guard set_capability A.set_capability.json ...` works.
    The report itself carries the "kind" suite as its "items"."""
    paths = []
    for name, items in rep.get("suite_items", {}).items():
        if name == "kind":
            continue
        p = out.with_name(f"{out.stem}.{name}.json")
        p.write_text(json.dumps({"suite": name, "items": items}))
        paths.append(p)
    return paths


def evaluate(adapter: Any, rows: list[dict[str, Any]], *, workers: int = 1, progress: bool = True,
             raw_out: pathlib.Path | None = None, index: dict[str, int] | None = None) -> dict[str, Any]:
    t0 = time.time()
    raws, judged, lat = score_rows(adapter, rows, workers=workers, progress=progress)
    if raw_out:                                            # model replies to held-out requests: evaluation data
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        G.write_jsonl(raw_out, ({"id": r.get("id"), "raw": raw, "EVAL_ONLY": True} for r, (raw, _) in zip(rows, raws)))
    rep = summarize(rows, judged)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["latency_s_p50"] = round(statistics.median(lat), 3) if lat else None
    rep["suite_items"] = item_records(rows, judged, index)
    rep["items"] = rep["suite_items"]["kind"]              # what compare_runs.py / promotion_gate.py read
    wrong = [{"text": r["text"], "category": r["category"], "gold": r["first"], "reply": raw[:300], "misuse": j["misuse"]}
             for r, (raw, _), j in zip(rows, raws, judged) if not j["kind"]]
    random.Random(7).shuffle(wrong)
    rep["wrong_examples"] = wrong[:40]
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=pathlib.Path, help="folder written by gen_intent_kinds.py")
    ap.add_argument("--adapter", required=True, choices=("actor", "s2", "s1"))
    ap.add_argument("--endpoint", default="", help="OpenAI-compatible base URL of a running local server (.../v1)")
    ap.add_argument("--serve", default="", help="start llama-server for this GGUF ('auto' = the installed model)")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--engine", default="", help="folder with llama-server and its libraries")
    ap.add_argument("--memory", default="10G", help="MemoryMax of the server unit")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=4, help="server slots = concurrent requests")
    ap.add_argument("--gpu-layers", type=int, default=0, help="> 0: offload to the GPU under the shared GPU lock")
    ap.add_argument("--schema", choices=("runtime", "none", "say-last"), default="runtime",
                    help="runtime = send the JSON schema as the OS does; none = free text (the model alone); "
                         "say-last (actor) = the runtime schema with the keys in the order the actors were trained on")
    ap.add_argument("--s1-dir", type=pathlib.Path, default=pathlib.Path("~/.local/share/obuntu/models/s1"))
    ap.add_argument("--min-p", type=float, default=0.5, help="S1: below this intent confidence it abstains")
    ap.add_argument("--prompt-file", type=pathlib.Path, default=None,
                    help="actor: use this system prompt (a text file, or a JSON file with a \"system\" key, as "
                         "tools/bench/prompt_opt.py writes) instead of the runtime's ELEMENTS_SYSTEM")
    ap.add_argument("--limit", type=int, default=0, help="score a seeded sample of this many rows")
    ap.add_argument("--label", default="", help="model name for the report")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--raw-out", type=pathlib.Path, default=None, help="also save every raw reply (jsonl, EVAL_ONLY)")
    ap.add_argument("--from-raw", type=pathlib.Path, default=None,
                    help="score replies saved with --raw-out instead of asking a model")
    a = ap.parse_args(argv)
    all_rows = G.read_jsonl(a.data / G.HELDOUT_FILE)
    index = {r["id"]: n for n, r in enumerate(all_rows)}
    rows = pick(all_rows, a.limit)
    system = load_prompt_file(a.prompt_file) if a.prompt_file else None
    if system and a.adapter != "actor":
        ap.error("--prompt-file is for --adapter actor")
    unit = ""
    try:
        if a.from_raw:
            acts = a.s1_dir.expanduser() / "actions.jsonl"
            adapter: Any = Replay(a.adapter, a.from_raw, min_p=a.min_p,
                                  actions={x["id"]: x for x in G.read_jsonl(acts)} if a.adapter == "s1" and acts.is_file() else {})
            rows = [r for r in rows if r["id"] in adapter.raw]
            model, workers = str(a.from_raw), 1
        elif a.adapter == "s1":
            bundle = a.s1_dir.expanduser()
            adapter = S1Adapter(bundle, a.min_p)
            model = str(bundle)
            workers = 1
        else:
            endpoint = a.endpoint
            model = a.endpoint
            if a.serve:
                gguf = _first(MODEL_PATHS[a.adapter], f"{a.adapter} GGUF") if a.serve == "auto" else pathlib.Path(a.serve).expanduser()
                engine = pathlib.Path(a.engine).expanduser() if a.engine else _first(ENGINE_DIRS, "llama-server folder")
                if port_in_use(a.port):
                    raise SystemExit(f"port {a.port} is in use: pick another --port (a running server is never touched)")
                unit = f"intent-kinds-eval-{a.adapter}-{a.port}"
                cmd = server_command(gguf, a.port, unit=unit, engine=engine, memory=a.memory, threads=a.threads,
                                     parallel=a.parallel, gpu_layers=a.gpu_layers)
                print("starting:", " ".join(cmd), file=sys.stderr)
                subprocess.run(cmd, check=True)
                if not wait_ready(a.port):
                    raise SystemExit(f"llama-server did not come up: journalctl --user -u {unit}")
                endpoint, model = f"http://127.0.0.1:{a.port}/v1", str(gguf)
            if not endpoint:
                ap.error("--endpoint or --serve is required for this adapter")
            chat = ChatModel(endpoint, max_tokens=384 if a.adapter == "actor" else 640, schema_mode=a.schema)
            adapter = ActorAdapter(chat, system) if a.adapter == "actor" else S2Adapter(chat)
            workers = a.parallel
        rep = evaluate(adapter, rows, workers=workers, raw_out=a.raw_out, index=index)
        chat = getattr(adapter, "chat", None)
        if chat is not None:
            rep["server"] = timing_summary(chat.meta)
            if a.adapter == "actor":
                rep["prompt"] = {"file": a.prompt_file.name if a.prompt_file else "runtime ELEMENTS_SYSTEM",
                                 "sha1": prompt_sha(adapter.system), "chars": len(adapter.system),
                                 "tokens": chat.count_tokens(adapter.system)}
    finally:
        if unit:
            peak = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MemoryPeak", "--value"],
                                  capture_output=True, text=True).stdout.strip()
            subprocess.run(["systemctl", "--user", "stop", unit], check=False)
            print(f"stopped {unit} (MemoryPeak {peak})", file=sys.stderr)
    rep["model"] = {"label": a.label or a.adapter, "adapter": a.adapter, "source": pathlib.Path(model).name,
                    "schema": a.schema if a.adapter != "s1" else None, "min_p": a.min_p if a.adapter == "s1" else None,
                    "gpu_layers": a.gpu_layers if a.adapter != "s1" else None}
    rep["heldout"] = {"file": G.HELDOUT_FILE, "rows": len(rows)}
    if getattr(getattr(adapter, "chat", None), "degraded", None):
        rep["model"]["server_refused"] = sorted(adapter.chat.degraded)
    print(table(rep["model"]["label"], rep))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        write_suite_files(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
