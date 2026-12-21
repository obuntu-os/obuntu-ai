#!/usr/bin/env python3
"""gen_intent_kinds: is it a setting, an app, a website, or something to do inside an app?

    python3 tools/datasets/gen_intent_kinds.py --out DIR [--seed 7] [--n-train 6000] [--n-heldout 1200]

The on-device models kept answering "open_app" for things that are not apps: a setting ("dark mode",
"bluetooth", "do not disturb"), or an action inside an app that is already open ("skip this song", "new
tab", "reply to that email", "mute the call"), often with no target at all. This script writes requests the
way people say them, each labelled with the correct FIRST action and its arguments:

  set        {"action":"set","capability":<Agent API id>,"value":...}   every settable capability, real ids
  open_app   {"action":"open_app","target":...}       a real app, a generic name (browser, files, terminal,
                                                      settings, mail, calendar, music) or a settings panel
  in_app     {"action":"focus_window","target":<app>} then the step in that app (its own shortcut); when
                                                      the app already has focus, the step comes first.
                                                      Never an open_app
  open_url   {"action":"open_url","text":"https://..."}   a website

Phrasing varies: British and American wording, "can you ...", questions, typos, dictated speech (no
punctuation, fillers, spelled-out numbers, split words), bare statements ("it's too loud"), and negations
("don't open settings, just turn off bluetooth"). Hard negatives sit next to each other: "open the
bluetooth settings" (open_app) against "turn bluetooth on" (set), "open spotify" against "skip this song in
spotify", "open a new tab" (in_app, despite the verb).

Two splits, built from DISJOINT phrase templates (tools/datasets/intent_kinds_lexicon.py):

  DIR/train/intent_kinds_train.jsonl        training rows
  DIR/heldout/intent_kinds_heldout.jsonl    scored by tools/bench/intent_kinds_eval.py, never trained on.
                                            The folder holds the EVAL_ONLY markers the repo's guards look for
                                            (tools/datasets/decontam.py, tools/training/make_imatrix.py) and
                                            every row has "EVAL_ONLY": true.

A train row whose text equals, or nearly equals (token Jaccard >= 0.8), a held-out text is dropped here, and
the mix builders run tools/datasets/decontam.py against the held-out folder again. The held-out split also
has apps, websites and values the train split never mentions ("novel": true).

With the Obuntu OS checkout present (tools/obuntu_paths.py), the train split is also written in each model's
own format, using the runtime's prompts:

  DIR/train/intent_kinds_actor.jsonl   Pilot one-action JSON (Actor / Actor-lite), incl. the in-app 2nd step
  DIR/train/intent_kinds_s2.jsonl      planner chat rows (S2): a setting or app launch is one command step,
                                       an in-app action is one gui step in that app
  DIR/train/intent_kinds_s1.jsonl      router rows (S1), only where S1 has a label for it

Deterministic for a given --seed. CPU only, no LLM, no personal data. Generated files are never committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any, Iterable

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import intent_kinds_lexicon as L  # noqa: E402

CATEGORIES = ("set", "open_app", "in_app", "open_url")
MIX = {"set": 0.46, "open_app": 0.20, "in_app": 0.24, "open_url": 0.10}
SPLITS = {"train": "t", "heldout": "h"}
TRAIN_FILE = "train/intent_kinds_train.jsonl"
HELDOUT_FILE = "heldout/intent_kinds_heldout.jsonl"
MARKERS = ("EVAL_ONLY", ".EVAL_ONLY")
NEAR_DUP = 0.8

# The planner's one-line command for a boolean setting (on, off). Where the runtime has a direct pattern
# (agent_api.match_intent: "turn night light on", "mute the sound") the wording matches it.
BOOL_COMMANDS: dict[str, tuple[str, str]] = {
    "network.wifi": ("turn Wi-Fi on", "turn Wi-Fi off"),
    "network.bluetooth": ("turn Bluetooth on", "turn Bluetooth off"),
    "network.airplane": ("turn airplane mode on", "turn airplane mode off"),
    "display.night_light": ("turn night light on", "turn night light off"),
    "notifications.dnd": ("turn do not disturb on", "turn do not disturb off"),
    "audio.mute": ("mute the sound", "unmute the sound"),
    "audio.mic_mute": ("mute the microphone", "unmute the microphone"),
    "dock.visible": ("show the dock", "hide the dock"),
    "bar.visible": ("show the top bar", "hide the top bar"),
    "bar.autohide": ("turn top bar auto-hide on", "turn top bar auto-hide off"),
    "bar.seconds": ("show seconds on the clock", "hide seconds on the clock"),
    "bar.battery_pct": ("show the battery percentage", "hide the battery percentage"),
    "bar.notifications": ("show the notification bell", "hide the notification bell"),
    "titlebars.enabled": ("turn window title bars on", "turn window title bars off"),
    "screensaver.enabled": ("turn the screensaver on", "turn the screensaver off"),
    "power.keep_awake": ("keep the computer awake", "let the computer sleep again"),
    "input.touchpad": ("turn the touchpad on", "turn the touchpad off"),
}
# window classes that would make an in-app request ambiguous if both were open
CONFLICTS = [{"teams-for-linux", "zoom", "discord"}, {"Slack", "discord", "signal"},
             {"code", "libreoffice-writer", "mousepad", "obsidian", "gimp"}, {"spotify", "vlc"},
             {"firefox", "com.mitchellh.ghostty"}, {"com.mitchellh.ghostty", "foot"}]
NOT_TO_OPEN = ("settings", "the settings app", "the settings window", "anything")
BRITISH_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, L.BRITISH_MARKERS)) + r")\b")
AMERICAN_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, L.AMERICAN_MARKERS)) + r")\b")
OPEN_VERB_RE = re.compile(r"\b(open|launch|start|bring up|pull up|pop|fire up|load up)\b")
SETTING_WORD_RE = re.compile(r"\b(bluetooth|wi-?fi|network|sound|volume|audio|display|screen|brightness|notification|"
                             r"power|battery|dock|appearance|theme|keyboard|touchpad|night light|dark mode|wallpaper|"
                             r"vpn)\b")


# ------------------------------------------------------------------------------------------------ text helpers
def norm_text(s: str) -> str:
    """Same normalisation as tools/datasets/decontam.py."""
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def toks(s: str) -> frozenset[str]:
    return frozenset(norm_text(s).split())


def template_bag(tpl: str) -> frozenset[str]:
    """Words of a template without its slots: two templates with the same bag are the same phrase re-ordered."""
    return toks(re.sub(r"\{\w+\}", " ", tpl.lstrip("=")))


def fmt_number(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def j(**kw: Any) -> str:
    return json.dumps(kw, ensure_ascii=False, separators=(",", ":"))


def cap_first(s: str) -> str:
    return s[:1].upper() + s[1:]


# ------------------------------------------------------------------------------------------------ concepts
class Concept:
    """One thing a person can mean (a capability value, an app, an in-app action, a website) with the
    templates that say it in one split. make(rng) returns (core, template, fields)."""

    def __init__(self, category: str, key: str, templates: list[str], weight: int = 1, **kw: Any):
        self.category, self.key, self.templates, self.weight, self.kw = category, key, templates, weight, kw


def _set_concepts(sp: str) -> list[Concept]:
    out: list[Concept] = []
    for cap, spec in L.BOOL_SETTINGS.items():
        for i, val in enumerate(("on", "off")):
            tpls = list(spec[val][sp])
            if spec.get("nouns"):
                tpls += (L.ON if val == "on" else L.OFF)[sp]
            cmd = BOOL_COMMANDS[cap][i]
            out.append(Concept("set", f"{cap}={val}", tpls, weight=2 if spec.get("nouns") else 1, cap=cap,
                               value=val, nouns=spec.get("nouns") or [], s2=cmd, say=cap_first(cmd)))
    for cap, vals in L.ENUM_SETTINGS.items():
        for val, ph in vals.items():
            out.append(Concept("set", f"{cap}={val}", list(ph[sp]), cap=cap, value=val, s2=ph["s2"], say=ph["say"]))
    for cap, spec in L.NUMBER_SETTINGS.items():
        for val, ph in spec["rel"].items():
            out.append(Concept("set", f"{cap}={val}", list(ph[sp]), cap=cap, value=val, s2=ph["s2"], say=ph["say"]))
        if spec["values"]:
            out.append(Concept("set", f"{cap}=<number>", list(spec.get("abs", L.ABS)[sp]), weight=3, cap=cap,
                               numbers=spec["values"], nouns=spec["nouns"], percent=bool(spec.get("scale_percent")),
                               s2=spec["s2_abs"], say=spec["say_abs"]))
    for cap, spec in L.STRING_SETTINGS.items():
        seen = [(said, v, False) for said, v in spec.get("values", [])]
        novel = [(said, v, True) for said, v in spec.get("novel", [])] if sp == "h" else []
        if seen:
            out.append(Concept("set", f"{cap}=<value>", list(spec["frames"][sp]), weight=2, cap=cap,
                               choices=seen + novel, s2=spec["s2"], say=spec["say"]))
        for val, ph in spec.get("fixed", {}).items():
            out.append(Concept("set", f"{cap}={val}", list(ph[sp]), cap=cap, value=val, s2=ph["s2"], say=ph["say"]))
    return out


def _app_concepts(sp: str) -> list[Concept]:
    out = []
    for app in L.APPS:
        if app.get("novel") and sp != "h":
            continue
        out.append(Concept("open_app", f"app:{app['target']}", list(L.OPEN_FRAMES[sp]),
                           weight=2 if app["generic"] else 1, app=app))
    for topic, target in L.PANELS:
        out.append(Concept("open_app", f"panel:{topic}", list(L.PANEL_FRAMES[sp]), topic=topic, target=target))
    return out


def _in_app_concepts(sp: str) -> list[Concept]:
    out = []
    for app in L.IN_APP:
        if app.get("novel") and sp != "h":
            continue
        for act in app["actions"]:
            if act[sp]:
                out.append(Concept("in_app", f"{app['class']}:{act['id']}", list(act[sp]), app=app, act=act))
    return out


def _url_concepts(sp: str) -> list[Concept]:
    sites = [(s, False) for s in L.SITES] + ([(s, True) for s in L.SITES_NOVEL] if sp == "h" else [])
    return [Concept("open_url", f"site:{s}", list(L.URL_FRAMES[sp]), site=s, novel=nv) for s, nv in sites]


def concepts(sp: str) -> dict[str, list[Concept]]:
    return {"set": _set_concepts(sp), "open_app": _app_concepts(sp), "in_app": _in_app_concepts(sp),
            "open_url": _url_concepts(sp)}


# ------------------------------------------------------------------------------------------------ scenes
def _conflicts(a: str, b: str) -> bool:
    return a == b or any(a in g and b in g for g in CONFLICTS)


def _state(rng: random.Random) -> dict[str, Any]:
    theme = rng.choice(L.THEMES)
    return {"theme": theme, "mode": "light" if theme in L.LIGHT_THEMES else "dark",
            "volume": rng.choice((20, 30, 40, 50, 60, 70, 80)), "muted": False,
            "brightness": rng.choice((30, 40, 50, 60, 70, 80)), "dnd": False, "workspace": rng.randint(2, 6)}


def _unmet(state: dict[str, Any], cap: str, value: str, rng: random.Random) -> None:
    """Make sure the request is not already true on screen (else the right answer would be "done")."""
    if cap == "appearance.mode" and value in ("dark", "light"):
        state["mode"] = "light" if value == "dark" else "dark"
        state["theme"] = rng.choice([t for t in L.THEMES if (t in L.LIGHT_THEMES) == (state["mode"] == "light")])
    elif cap == "audio.mute":
        state["muted"] = value == "off"
    elif cap == "notifications.dnd":
        state["dnd"] = value == "off"
    elif cap in ("audio.volume", "display.brightness"):
        k = "volume" if cap == "audio.volume" else "brightness"
        if value.startswith("+") or value == "100":
            state[k] = rng.choice((20, 30, 40, 50, 60))
        elif value.startswith("-"):
            state[k] = rng.choice((40, 50, 60, 70, 80))
        else:
            state[k] = rng.choice([v for v in (20, 35, 45, 55, 65, 85) if str(v) != value])
    elif cap == "workspace.active" and value.isdigit() and int(value) == state["workspace"]:
        state["workspace"] = int(value) % 6 + 1


def make_scene(rng: random.Random, *, must: str | None = None, focus: bool = False, avoid: Iterable[str] = (),
               cap: str = "", value: str = "") -> dict[str, Any]:
    """Windows the model is told are open. must = a class that has to be open; focus = it has focus."""
    avoid = set(avoid)
    pool = [c for c, _ in L.BACKGROUND_WINDOWS
            if c not in avoid and not (must and _conflicts(c, must))]
    n = rng.choice((0, 1, 1, 2, 2, 3)) if not must else rng.choice((1, 1, 2, 2) if not focus else (0, 1, 1, 2))
    wins = rng.sample(pool, min(n, len(pool)))
    if must:
        wins.insert(rng.randint(0, len(wins)), must)
        active = must if focus else (rng.choice([w for w in wins if w != must]) if len(wins) > 1 else None)
    else:
        active = rng.choice(wins) if wins and rng.random() < 0.85 else None
    state = _state(rng)
    if cap:
        _unmet(state, cap, value, rng)
    return {"active": active, "windows": [{"class": c, "ws": i + 1} for i, c in enumerate(wins)], "state": state}


def scene_block(scene: dict[str, Any], style: str = "runtime") -> str:
    """The <screen untrusted> block. "runtime" follows perception.format_for_model + agent_api.state_line;
    "compact" is the short form the actor's synthetic training rows use (actor_data.synth_linux_steps)."""
    wins, active, st = scene["windows"], scene["active"], scene["state"]
    title = lambda c: L.WINDOW_TITLES.get(c, c)  # noqa: E731
    lines = ["<screen untrusted>"]
    if style == "compact":
        lines.append(f"ACTIVE WINDOW: {active or 'none'}")
        if wins:
            lines.append("OPEN WINDOWS: " + " | ".join(f"{w['class']}(ws:{w['ws']})" for w in wins))
        lines.append("PERCEPTION: atspi (0 elements)")
        lines.append("</screen>")
        return "\n".join(lines)
    if active:
        ws = next(w["ws"] for w in wins if w["class"] == active)
        lines.append(f"ACTIVE WINDOW: {active} — \"{title(active)}\" (ws:{ws}, rect:0,0 1920x1080)")
    else:
        lines.append("ACTIVE WINDOW: none")
    if wins:
        lines.append("OPEN WINDOWS: " + " | ".join(f"{w['class']}(\"{title(w['class'])[:30]}\",ws:{w['ws']})" for w in wins))
    bits = [f"theme={st['theme']} ({st['mode']})", f"volume={st['volume']}%", f"muted={'yes' if st['muted'] else 'no'}",
            f"brightness={st['brightness']}%", f"dnd={'on' if st['dnd'] else 'off'}", f"workspace={st['workspace']}"]
    if active:
        bits.append(f"focused={active}")
    if wins:
        bits.append("running=" + ",".join(w["class"] for w in wins))
    lines.append("SYSTEM STATE: " + " | ".join(bits) + " | change settings with the set action")
    lines.append("PERCEPTION: atspi (0 elements)")
    lines.append("ELEMENTS: (none exposed — use open_app, open_url, key shortcuts, or locate_visual)")
    lines.append("</screen>")
    return "\n".join(lines)


def user_prompt(goal: str, block: str, history: list[str]) -> str:
    """Same text as computer/providers/jsonplan.build_user_prompt for a text-only observation."""
    hist = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(history[-8:])) or "(none yet)"
    return "\n\n".join([f"GOAL: {goal}", f"STEP: {len(history) + 1}", f"HISTORY:\n{hist}", block,
                        "Return ONE JSON object for the next action."])


# ------------------------------------------------------------------------------------------------ one request
def _fill(c: Concept, sp: str, rng: random.Random) -> dict[str, Any] | None:
    """Pick a template of this concept and fill it. Returns the row without framing, or None."""
    tpl = rng.choice(c.templates)
    bare = tpl.startswith("=")
    core, kw = tpl.lstrip("="), c.kw
    row: dict[str, Any] = {"category": c.category, "concept": c.key, "template": tpl, "novel": False, "tags": [],
                           "then": [], "accept": []}
    if c.category == "set":
        cap, value, said = kw["cap"], kw.get("value"), ""
        if "numbers" in kw:
            n = rng.choice(kw["numbers"])
            value = fmt_number(n / 100) if kw["percent"] else str(n)
            said = str(n)
        elif "choices" in kw:
            said, value, row["novel"] = rng.choice(kw["choices"])
        if "{n}" in core:
            if not kw.get("nouns"):
                return None
            core = core.replace("{n}", rng.choice(kw["nouns"]))
        core = core.replace("{v}", said)
        row.update(first={"action": "set", "capability": cap, "value": value},
                   s2={"kind": "command", "app": "", "instruction": kw["s2"].replace("{v}", said)},
                   say=kw["say"].replace("{v}", said), scene=make_scene(rng, cap=cap, value=value))
        not_this = rng.choice(NOT_TO_OPEN)
        if not bare and rng.random() < 0.10:
            wrap = rng.choice(L.NEGATIONS[sp])
            core, bare = wrap.format(x=not_this, core=core), True
            row["template"] = f"{wrap} | {tpl}"
            row["tags"] += ["negation", "hard:negation"]
    elif c.category == "open_app" and "app" in kw:
        app = kw["app"]
        name = rng.choice(app["names"][sp])
        core = core.replace("{a}", name)
        row.update(first={"action": "open_app", "target": app["target"]}, accept=sorted(set(app["accept"])),
                   s2={"kind": "command", "app": "", "instruction": f"open {app['label']}"},
                   say=f"Opening {app['label']}"[:60], novel=bool(app.get("novel")),
                   scene=make_scene(rng, avoid=app["classes"]))
        if app["generic"]:
            row["tags"].append("generic_app")
    elif c.category == "open_app":
        topic, target = kw["topic"], kw["target"]
        core = core.replace("{t}", topic)
        row.update(first={"action": "open_app", "target": target},
                   accept=sorted({target, "settings", "system settings", topic, f"{topic} settings",
                                  f"{topic} preferences", f"{topic} options"}),
                   s2={"kind": "command", "app": "", "instruction": f"open the {topic} settings"},
                   say=f"Opening {topic} settings", scene=make_scene(rng))
        row["tags"].append("hard:settings_panel")
        if not bare and rng.random() < 0.15:
            wrap = rng.choice(L.LOOK_ONLY[sp])
            core, bare = wrap.format(core=core), True
            row["template"] = f"{wrap} | {tpl}"
            row["tags"] += ["negation", "hard:negation"]
    elif c.category == "in_app":
        app, act = kw["app"], kw["act"]
        cls, focus = app["class"], rng.random() < 0.4
        name = rng.choice(app["names"])
        named = any(w in core for w in name.split() if len(w) > 3)
        if not named and rng.random() < 0.45:
            ref = rng.choice(L.APP_REF[sp])
            bare = bare or not ref.startswith("{core}")
            core = ref.format(core=core, app=name)
            row["template"] = f"{ref} | {tpl}"
            named = True
        elif not bare and rng.random() < 0.07:
            wrap = rng.choice(L.NEGATIONS_APP[sp])
            core, bare, named = wrap.format(app=name, core=core), True, True
            row["template"] = f"{wrap} | {tpl}"
            row["tags"] += ["negation", "hard:negation"]
        if not named and not act.get("own"):
            focus = True         # "undo that" means the window in front: only label it for the app when it is
        step = {"action": "key", "text": act["key"]}
        first = step if focus else {"action": "focus_window", "target": cls}
        row.update(first=first, then=[] if focus else [step], novel=bool(app.get("novel")),
                   accept=sorted({cls, cls.lower(), app["label"].lower(), *app["names"]}),
                   s2={"kind": "gui", "app": app["label"], "instruction": act["s2"]},
                   say=act["say"] if focus else f"Switching to {app['label']}", say_then=act["say"],
                   scene=make_scene(rng, must=cls, focus=focus), app={"class": cls, "label": app["label"]},
                   s1_media=act.get("s1") == "media")
        row["tags"].append("app_focused" if focus else "app_in_background")
        row["tags"].append("app_named" if named else "app_unnamed")
    else:
        site = kw["site"]
        core = core.replace("{u}", site)
        row.update(first={"action": "open_url", "text": "https://" + site}, novel=kw["novel"],
                   accept=[re.sub(r"^www\.", "", site.split("/")[0])],
                   s2={"kind": "command", "app": "", "instruction": f"open {site}"}, say=f"Opening {site}"[:60],
                   scene=make_scene(rng))
        if re.search(r"browser|firefox|tab", tpl):
            row["tags"].append("hard:url_in_browser")
    row["core"], row["bare"] = core, bare
    return row


def _frame(row: dict[str, Any], sp: str, rng: random.Random) -> str:
    opener = rng.choice((L.BARE_OPENERS if row["bare"] else L.OPENERS)[sp])
    closer = rng.choice(L.CLOSERS[sp])
    if closer == " for me" and re.search(r"\b(me|i)\b", row["core"]):
        closer = ""              # "show me chrome for me"
    row["opener"], row["closer"] = opener, closer
    text = opener + row["core"] + closer
    if opener in L.QUESTION_OPENERS and rng.random() < 0.45:
        text += "?"
        row["tags"].append("question")
    return text


_NUM_RE = re.compile(r"(?<![\w.:])(\d{1,3})(?![\w.:]|-hour)")


def voice_style(text: str, sp: str, rng: random.Random) -> str:
    """How a dictated request arrives: no punctuation, spelled-out numbers, split words, fillers."""
    t = text.lower().replace("%", " percent")
    t = re.sub(r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)+)((?:/[a-z0-9-]+)*)",
               lambda m: m.group(1).replace(".", " dot ") + m.group(2).replace("/", " slash "), t)
    t = _NUM_RE.sub(lambda m: L.NUMBER_WORDS.get(int(m.group(1)), m.group(1)), t)
    for a, b in L.ASR_SPLITS.items():
        t = re.sub(rf"\b{re.escape(a)}\b", b, t)
    t = re.sub(r"[^\w\s':]", " ", t)
    words = t.split()
    if rng.random() < 0.4:
        words.insert(0, rng.choice(L.FILLERS[sp]))
    elif len(words) > 3 and rng.random() < 0.25:
        words.insert(rng.randint(1, 2), rng.choice(L.FILLERS[sp]))
    return " ".join(words)


def typo_style(text: str, rng: random.Random) -> str:
    """One slip of the fingers in one longer word (never in a number or a web address)."""
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w, k = words[i], rng.randint(1, len(words[i]) - 2)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        w = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    elif op == "drop":
        w = w[:k] + w[k + 1:]
    else:
        w = w[:k] + w[k] + w[k:]
    words[i] = w
    return " ".join(words)


def make_row(c: Concept, split: str, rng: random.Random) -> dict[str, Any] | None:
    sp = SPLITS[split]
    row = _fill(c, sp, rng)
    if row is None:
        return None
    text = _frame(row, sp, rng)
    r = rng.random()
    if r < 0.18:
        text = voice_style(text, sp, rng)
        row["tags"].append("voice")
    elif r < 0.30:
        new = typo_style(text, rng)
        if new != text:
            text = new
            row["tags"].append("typo")
    elif r < 0.50:
        text = cap_first(text) + (rng.choice((".", "", "")) if not text.endswith("?") else "")
    low = f" {text.lower()} "
    if BRITISH_RE.search(low):
        row["tags"].append("british")
    if AMERICAN_RE.search(low):
        row["tags"].append("american")
    if row["template"].startswith("=") and re.search(r"\b(too|can't|can barely|i need|i want|i don't|i'm|i keep)\b", low):
        row["tags"].append("statement")
    if row["category"] in ("set", "in_app") and OPEN_VERB_RE.search(low):
        row["tags"].append("hard:open_verb")
    if row["category"] == "open_app" and "hard:settings_panel" not in row["tags"] and SETTING_WORD_RE.search(low):
        row["tags"].append("hard:settings_panel")
    if row["novel"]:
        row["tags"].append("novel")
    row["tags"] = sorted(set(row["tags"]))
    row["text"] = row["goal"] = text          # "goal" too: build_s2_mix's near-duplicate check reads it
    row["split"] = split
    row["id"] = f"ik-{sp}-" + hashlib.sha1(text.encode()).hexdigest()[:12]
    for k in ("core", "bare"):
        del row[k]
    if split == "heldout":
        row["EVAL_ONLY"] = True
    return row


# ------------------------------------------------------------------------------------------------ splits
class NearIndex:
    """Exact (normalised) and near (token Jaccard) matches against a set of texts: the held-out set."""

    def __init__(self, texts: Iterable[str] = ()):
        self.exact: set[str] = set()
        self.bags: list[frozenset[str]] = []
        self.index: dict[str, list[int]] = {}
        for t in texts:
            self.add(t)

    def add(self, text: str) -> None:
        self.exact.add(norm_text(text))
        bag = toks(text)
        if bag:
            for w in bag:
                self.index.setdefault(w, []).append(len(self.bags))
            self.bags.append(bag)

    def hit(self, text: str, thr: float = NEAR_DUP) -> str | None:
        if norm_text(text) in self.exact:
            return "exact"
        bag = toks(text)
        if len(bag) < 3:
            return None
        counts: dict[int, int] = {}
        for w in bag:
            for i in self.index.get(w, ()):
                counts[i] = counts.get(i, 0) + 1
        return "near" if any(n / len(bag | self.bags[i]) >= thr for i, n in counts.items()) else None


def build_split(split: str, n: int, seed: int, *, against: NearIndex | None = None) -> tuple[list[dict], dict]:
    """n rows of one split, the categories in MIX proportions, concepts taken in turn so none dominates."""
    rng = random.Random(f"{seed}:{split}")
    by_cat = concepts(SPLITS[split])
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    dropped = {"exact": 0, "near": 0}
    for cat in CATEGORIES:
        want = round(n * MIX[cat])
        pool = [c for c in by_cat[cat] for _ in range(c.weight)]
        got, misses = 0, 0
        while got < want and misses < 60 * len(pool):
            rng.shuffle(pool)
            for c in pool:
                if got >= want:
                    break
                row = make_row(c, split, rng)
                key = norm_text(row["text"]) if row else ""
                if not row or not key or key in seen:
                    misses += 1
                    continue
                why = against.hit(row["text"]) if against is not None else None
                if why:
                    dropped[why] += 1
                    misses += 1
                    continue
                seen.add(key)
                rows.append(row)
                got += 1
    rng.shuffle(rows)
    return rows, dropped


def stats_of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cats: dict[str, int] = {}
    tags: dict[str, int] = {}
    caps: set[str] = set()
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
        for t in r["tags"]:
            tags[t] = tags.get(t, 0) + 1
        if r["first"]["action"] == "set":
            caps.add(r["first"]["capability"])
    return {"rows": len(rows), "by_category": cats, "by_tag": dict(sorted(tags.items())),
            "capabilities": len(caps), "templates": len({r["template"] for r in rows}),
            "concepts": len({r["concept"] for r in rows})}


def generate(*, seed: int = 7, n_train: int = 6000, n_heldout: int = 1200) -> dict[str, Any]:
    """Both splits in memory: {"train": rows, "heldout": rows, "stats": {...}}. Held-out is built first and
    every train row is checked against it."""
    heldout, _ = build_split("heldout", n_heldout, seed)
    index = NearIndex(r["text"] for r in heldout)
    train, dropped = build_split("train", n_train, seed, against=index)
    stats = {"seed": seed, "train": stats_of(train), "heldout": stats_of(heldout),
             "train_candidates_dropped_as_heldout_overlap": dropped,
             "capabilities_in_registry_copy": len(L.CAPABILITIES)}
    return {"train": train, "heldout": heldout, "stats": stats}


# ------------------------------------------------------------------------------------------------ renderers
def actor_answer(action: dict[str, Any], say: str) -> str:
    a = action["action"]
    if a == "set":
        return j(action="set", capability=action["capability"], value=action["value"], say=say)
    if a in ("open_app", "focus_window"):
        return j(action=a, target=action["target"], say=say)
    return j(action=a, text=action["text"], say=say)            # open_url, key


def hist_line(action: dict[str, Any]) -> str:
    """One HISTORY line, as tools/training/actor/actor_data.hist_line writes it."""
    return " ".join(str(v) for k, v in action.items() if k in ("action", "capability", "value", "text", "target"))


def _style_for(row: dict[str, Any]) -> str:
    return "compact" if int(hashlib.sha1(row["id"].encode()).hexdigest(), 16) % 100 < 35 else "runtime"


def actor_rows(row: dict[str, Any], system: str, *, style: str | None = None) -> list[dict[str, Any]]:
    """Pilot text-mode training rows (same keys as actor_data's): the first action, and for an in-app request
    that started in the background the step in the app once it has focus."""
    style = style or _style_for(row)
    base = {"mode": "elements", "image": None, "system": system, "src": f"intent_kinds/{row['category']}",
            "text": row["text"]}
    out = [dict(base, user=user_prompt(row["text"], scene_block(row["scene"], style), []),
                answer=actor_answer(row["first"], row["say"]), gold=row["first"])]
    hist = [hist_line(row["first"])]
    scene = row["scene"]
    for step in row["then"]:
        scene = dict(scene, active=row["app"]["class"])
        out.append(dict(base, user=user_prompt(row["text"], scene_block(scene, style), hist),
                        answer=actor_answer(step, row.get("say_then") or row["say"]), gold=step))
        hist.append(hist_line(step))
    return out


def s2_steps(row: dict[str, Any]) -> list[dict[str, Any]]:
    s = row["s2"]
    return [{"kind": s["kind"], "app": s["app"], "instruction": s["instruction"], "output": "", "sensitive": False}]


def s2_row(row: dict[str, Any], planner: Any) -> dict[str, Any]:
    """A planner chat row in the format of gen_plans / build_s2_mix (planner = computer.planner)."""
    return {"messages": [{"role": "system", "content": planner.SYSTEM_PROMPT},
                         {"role": "user", "content": planner.user_message(row["text"])},
                         {"role": "assistant", "content": json.dumps({"steps": s2_steps(row)}, ensure_ascii=False)}],
            "goal": row["text"], "source": "intent_kinds", "family": f"intent_kinds:{row['concept']}"}


def s1_label(row: dict[str, Any]) -> dict[str, str] | None:
    """What the S1 router should answer, or None when S1 has no clean label for this request.

    S1 has no "set" head: it picks one of the OS actions in its bundle. Only the slotted quick actions
    (tools/datasets/obuntu_schema.slotted_actions) are stable ids we can label; an in-app action is a job for
    Pilot (route "pilot"), except media keys, which S1 runs itself."""
    f, cat = row["first"], row["category"]
    if cat == "in_app":
        return {"route": "act", "intent": "os.media"} if row.get("s1_media") else {"route": "pilot", "intent": "none"}
    if cat == "open_url":
        return {"route": "act", "intent": "os.open_url"}
    if cat == "open_app":
        if "generic_app" in row["tags"] or "hard:settings_panel" in row["tags"]:
            return None          # S1 has its own menu / key-binding actions for these: leave its labels alone
        return {"route": "act", "intent": "os.open_app"}
    cap, val = f["capability"], str(f["value"])
    signed = val[:1] in "+-"
    intent = {"audio.mute": "os.mute", "appearance.theme": "os.theme_set",
              "network.wifi": "os.radio", "network.bluetooth": "os.radio"}.get(cap)
    if cap == "audio.volume":
        intent = "os.volume_step" if signed else "os.volume_set"
    elif cap == "display.brightness" and signed:
        intent = "os.brightness"
    elif cap == "appearance.mode" and val in ("dark", "light"):
        intent = "os.theme_mode"
    return {"route": "act", "intent": intent} if intent else None


def s1_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """A router row in the format tools/training/train_s1.load_examples builds."""
    lab = s1_label(row)
    if lab is None:
        return None
    pilot = lab["route"] == "pilot"
    return {"text": row["text"], "route": lab["route"], "perception": "atspi" if pilot else "none", "job": "none",
            "intent": lab["intent"], "argv": None, "safety": "safe", "origin": "intent_kinds"}


def s1_rows(rows: Iterable[dict[str, Any]], intents: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Router rows for the requests S1 can be labelled on. intents = the labels of the S1 data being trained
    (rows whose action that data does not have are left out)."""
    known = set(intents) if intents is not None else None
    out = [x for x in (s1_row(r) for r in rows) if x]
    return [x for x in out if known is None or x["intent"] in known]


# ------------------------------------------------------------------------------------------------ files
def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: pathlib.Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def heldout_dir(root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(root) / "heldout"


def load_train(root: pathlib.Path, n: int | None = None, seed: int = 7) -> list[dict[str, Any]]:
    """The train split of a generated folder, for the mix builders. Refuses anything under an EVAL_ONLY
    marker, and takes a seeded sample of n rows (all rows when n is None or larger than the split)."""
    import decontam
    path = pathlib.Path(root) / TRAIN_FILE
    decontam.guard_paths([path])
    rows = [r for r in read_jsonl(path) if not r.get("EVAL_ONLY") and r.get("split") == "train"]
    if n is not None and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def _runtime() -> tuple[str, Any] | None:
    """(Pilot text-mode system prompt, planner module) from the OS checkout, or None when it is absent."""
    try:
        import obuntu_paths
        obuntu_paths.add_obuntu_lib()
        from computer import planner
        from computer.providers.jsonplan import ELEMENTS_SYSTEM
        return ELEMENTS_SYSTEM, planner
    except Exception:  # noqa: BLE001
        return None


def write(out: pathlib.Path, data: dict[str, Any], *, render: bool = True) -> dict[str, Any]:
    out = pathlib.Path(out)
    held = heldout_dir(out)
    held.mkdir(parents=True, exist_ok=True)
    for m in MARKERS:
        (held / m).write_text("Intent-kinds held-out set: evaluation only, never train on anything in this folder "
                              "(tools/datasets/decontam.py).\n")
    write_jsonl(out / HELDOUT_FILE, data["heldout"])
    write_jsonl(out / TRAIN_FILE, data["train"])
    stats = dict(data["stats"])
    rt = _runtime() if render else None
    if rt:
        system, planner = rt
        actor = [a for r in data["train"] for a in actor_rows(r, system)]
        s1 = s1_rows(data["train"])
        write_jsonl(out / "train/intent_kinds_actor.jsonl", actor)
        write_jsonl(out / "train/intent_kinds_s2.jsonl", (s2_row(r, planner) for r in data["train"]))
        write_jsonl(out / "train/intent_kinds_s1.jsonl", s1)
        stats["rendered"] = {"actor_rows": len(actor), "s2_rows": len(data["train"]), "s1_rows": len(s1)}
    elif render:
        stats["rendered"] = "skipped: the Obuntu OS checkout was not found (set OBUNTU_OS_DIR)"
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-heldout", type=int, default=1200)
    ap.add_argument("--no-render", action="store_true", help="only the two canonical files, no per-model formats")
    a = ap.parse_args(argv)
    data = generate(seed=a.seed, n_train=a.n_train, n_heldout=a.n_heldout)
    print(json.dumps(write(a.out, data, render=not a.no_render), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
