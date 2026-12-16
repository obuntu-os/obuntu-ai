"""Deterministic slot filling for the S1 intent head (pure stdlib, mirrored later in Rust).

The encoder picks the action id; this fills its slots from the words, using the action's slot spec
from actions.jsonl (integer ranges, enums, app list, url, free-text query) and builds the argv.
"""
from __future__ import annotations

import re
import sys
import pathlib
import urllib.parse
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
import gen_actions  # noqa: E402  (resolve_argv: one implementation of argv building)

NUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
       "eighty": 80, "ninety": 90, "hundred": 100, "a hundred": 100, "one hundred": 100}
ENUM_ALIASES = {"wi-fi": "wifi", "wireless": "wifi", "blue tooth": "bluetooth", "night": "dark",
                "enable": "on", "disable": "off", "next": "next", "skip": "next", "resume": "play"}
URL_RE = re.compile(r"\b((?:https?://)?[a-z0-9-]+(?:\s?(?:\.|dot)\s?[a-z0-9-]+)+)\b", re.I)


def _number(text: str) -> int | None:
    m = re.search(r"\b(\d{1,3})\b", text)
    if m:
        return int(m.group(1))
    low = text.lower()
    for w in sorted(NUM, key=len, reverse=True):
        if re.search(rf"\b{w}\b", low):
            base = NUM[w]
            m2 = re.search(rf"\b{w}[ -](one|two|three|four|five|six|seven|eight|nine)\b", low)
            return base + NUM[m2.group(1)] if m2 and base >= 20 else base
    return None


def fill(action: dict[str, Any], text: str) -> dict[str, Any]:
    low = " " + re.sub(r"[^\w\s.'%-]", " ", text.lower()) + " "
    for a, b in ENUM_ALIASES.items():
        low = low.replace(f" {a} ", f" {b} ")
    out: dict[str, Any] = {}
    for name, spec in (action.get("slots") or {}).items():
        if spec.get("enum"):
            hits = [v for v in spec["enum"] if re.search(rf"\b{re.escape(str(v).lower())}\b", low)]
            if name == "state" and not hits:
                hits = ["mute"] if " mute " in low else []
            if hits:
                out[name] = max(hits, key=lambda v: len(str(v)))
        elif spec.get("type") == "integer":
            n = _number(low)
            if n is not None:
                out[name] = max(int(spec.get("minimum", n)), min(int(spec.get("maximum", n)), n))
        elif name == "app":
            apps = sorted(spec.get("examples") or [], key=len, reverse=True)
            hit = next((a for a in apps if re.search(rf"\b{re.escape(a)}\b", low)), None)
            if not hit:
                m = re.search(r"\b(?:open|launch|start|close|quit|run|switch to)\s+(?:the\s+)?([\w .-]+?)(?:\s+(?:please|now|for me|app))?\s*$", low.strip())
                hit = m.group(1).strip() if m else None
            if hit:
                out[name] = hit
        elif name == "url":
            m = URL_RE.search(low)
            if m:
                out[name] = re.sub(r"\s?dot\s?", ".", m.group(1)).replace(" ", "")
        elif name == "query":
            m = re.search(r"\b(?:search(?: the web| online)? for|look up|google)\s+(.+?)(?:\s+(?:please|now|for me))?\s*$", low.strip())
            if m:
                out[name] = m.group(1).strip()
    return out


def argv_for(action: dict[str, Any], text: str) -> tuple[list[str], dict[str, Any], bool]:
    """(argv, slots, complete). complete=False when a slot is missing: ask instead of acting."""
    slots = fill(action, text)
    complete = all(k in slots for k in (action.get("slots") or {}))
    return gen_actions.resolve_argv(action, slots), slots, complete
