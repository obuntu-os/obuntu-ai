#!/usr/bin/env python3
"""gen_actions: Obuntu action schema + utterance -> action examples (CPU only, no LLM calls).

    python3 tools/datasets/gen_actions.py --out DIR [--per-action 12] [--seed 7]
            [--paraphrase-url http://127.0.0.1:8080/v1 --paraphrase-model NAME]   (optional, loopback only)

Writes to DIR:
  actions.jsonl          one action per line (obuntu_schema: id, label, argv/keys, slots, safety)
  intent_schema.json     JSON Schema the intent model decodes against (action_id enum + slots)
  utterances.jsonl       {"text", "action_id", "slots", "argv", "safety", "template", "split", "noise"}
  stats.json             counts per source/split

Paraphrases come from templates: verb/noun phrasing from the label, the menu path
("install" + "Docker"), request prefixes ("can you", "hey obuntu"), synonyms, and ASR-style
noise (lower-case, no punctuation, fillers, number words, common mis-hearings of Obuntu words).
Splits are by template family so the test split holds phrasings the model never saw.

The optional paraphrase hook asks a LOCAL OpenAI-compatible server (loopback only, refused
otherwise) for extra rewrites; it is off by default and never needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
import urllib.parse
import urllib.request
from typing import Any, Iterable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import obuntu_schema as S  # noqa: E402

PREFIXES = ("", "please ", "can you ", "could you ", "hey obuntu ", "obuntu ", "i want to ", "i'd like to ",
            "would you ", "go ahead and ")
SUFFIXES = ("", " please", " for me", " now", " thanks")
NOUN_VERBS = ("open", "show", "show me", "go to", "take me to", "bring up", "launch")
VERBS = {"open", "show", "switch", "toggle", "cycle", "take", "start", "stop", "install", "remove", "update",
         "restart", "reload", "launch", "run", "close", "lock", "move", "focus", "swap", "shrink", "expand",
         "set", "turn", "enable", "disable", "connect", "disconnect", "reset", "wipe", "pick", "send", "edit",
         "rollback", "mute", "unmute", "screenshot", "record", "zoom", "join", "leave", "reboot", "suspend",
         "logout", "hibernate", "shutdown", "check", "scan", "test", "new", "jump", "share", "explain",
         "query", "inspect", "clear", "add", "apply", "minimise", "restore", "pop", "centre", "toggle",
         "previous", "next", "former", "scroll", "cycle", "keep", "dismiss", "bring", "redact", "configure",
         "speak", "hands-free"}
SYNONYMS = [
    (r"\bwi-?fi\b", ("wifi", "wi-fi", "wireless")),
    (r"\bscreenshot\b", ("screenshot", "screen shot", "screen grab", "screen capture")),
    (r"\bdark\b", ("dark", "night")),
    (r"\bopen\b", ("open", "launch", "bring up")),
    (r"\bclose\b", ("close", "quit", "shut")),
    (r"\bsettings\b", ("settings", "preferences", "options")),
    (r"\bbluetooth\b", ("bluetooth", "blue tooth")),
    (r"\bturn on\b", ("turn on", "enable", "switch on")),
    (r"\bturn off\b", ("turn off", "disable", "switch off")),
    (r"\bvolume\b", ("volume", "sound")),
    (r"\bworkspace\b", ("workspace", "desktop", "space")),
    (r"\bnotifications?\b", ("notifications", "alerts")),
]
# How speech recognisers commonly mangle Obuntu words (teaches the intent model to cope)
MISHEARINGS = {"obuntu": ("oh buntu", "ubuntu", "a bunch of"), "hyprland": ("hyper land", "hyperland"),
               "quickshell": ("quick shell",), "tailscale": ("tail scale",), "ghostty": ("ghosty", "ghost tea"),
               "btop": ("bee top",), "zen": ("zen browser",), "nightlight": ("night light",),
               "pipewire": ("pipe wire",), "lazygit": ("lazy git",), "ollama": ("o llama", "olama")}
FILLERS = ("um ", "uh ", "er ", "so ", "okay ")
DEMO_QUERIES = ("weather in leeds", "python list comprehension", "train times to york", "how to boil an egg",
                "hyprland window rules", "best pizza near me", "rust borrow checker")
DEMO_URLS = ("github.com", "bbc.co.uk", "wikipedia.org", "news.ycombinator.com", "docs.python.org")


# Everyday phrasings per action (S1 v1 learnt only "volume up"-style templates and scored 0.25 on
# "make it louder"). Each entry: (text, slots). Slot words here must be understood by
# voice/s1.py fill() (it maps louder/quieter/higher/lower to up/down).
NATURAL: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "os.volume_step": [
        ("make it louder", {"dir": "up"}), ("make it quieter", {"dir": "down"}), ("louder", {"dir": "up"}),
        ("quieter", {"dir": "down"}), ("turn it up", {"dir": "up"}), ("turn it down", {"dir": "down"}),
        ("turn the sound up", {"dir": "up"}), ("turn the music down", {"dir": "down"}),
        ("a bit louder please", {"dir": "up"}), ("a little quieter", {"dir": "down"}),
        ("volume higher", {"dir": "up"}), ("volume lower", {"dir": "down"}), ("make the volume louder", {"dir": "up"}),
        ("softer please", {"dir": "down"}),
    ],
    "os.brightness": [
        ("make the screen brighter", {"dir": "up"}), ("make the screen darker", {"dir": "down"}),
        ("turn the brightness up", {"dir": "up"}), ("turn the brightness down", {"dir": "down"}),
        ("screen brighter", {"dir": "up"}), ("dim the screen", {"dir": "down"}), ("brighter please", {"dir": "up"}),
        ("it's too bright", {"dir": "down"}),
    ],
    "os.mute": [
        ("shut the sound off", {"state": "mute"}), ("mute it", {"state": "mute"}), ("silence", {"state": "mute"}),
        ("unmute it", {"state": "unmute"}), ("turn the sound back on", {"state": "unmute"}),
    ],
    "os.open_app": [(f"{verb} {{app}}", {}) for verb in
                    ("open", "launch", "start", "open up", "bring up", "fire up", "run", "can you open", "I want to use")],
}

# British English: everyday UK phrasing and politeness ("cheers", "a bit", "pop", "telly", "whack").
BRITISH: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "os.volume_step": [
        ("turn the telly up", {"dir": "up"}), ("turn the telly down a bit", {"dir": "down"}),
        ("whack the volume up", {"dir": "up"}), ("knock the volume down a bit", {"dir": "down"}),
        ("bit louder, cheers", {"dir": "up"}), ("bit quieter please", {"dir": "down"}),
        ("can you turn it down a touch", {"dir": "down"}), ("crank it up", {"dir": "up"}),
        ("that's a bit loud", {"dir": "down"}), ("I can't hear it", {"dir": "up"}),
    ],
    "os.brightness": [
        ("make the screen a bit brighter, cheers", {"dir": "up"}), ("screen's a bit dim", {"dir": "up"}),
        ("knock the brightness down", {"dir": "down"}), ("the screen's too bright", {"dir": "down"}),
        ("bump the brightness up a touch", {"dir": "up"}),
    ],
    "os.mute": [
        ("shush", {"state": "mute"}), ("put it on mute", {"state": "mute"}), ("pop it on mute", {"state": "mute"}),
        ("take it off mute", {"state": "unmute"}), ("sound back on please", {"state": "unmute"}),
    ],
    "os.open_app": [(f"{verb} {{app}}", {}) for verb in
                    ("pop open", "open up", "chuck up", "get up", "could you open", "can I have", "stick on")],
}
for _k, _v in BRITISH.items():
    NATURAL.setdefault(_k, []).extend(_v)
# Install/remove phrasings stay explicit ("install", "get", "download") so "open X" never means install.
INSTALL_VERBS = ("install", "get me", "download", "add", "set up")


def _lower_first(s: str) -> str:
    """Speech-like casing: lower-case words, keep acronyms (AI, VPN, GPU); '/' -> 'or', '&' -> 'and'."""
    s = s.replace(" / ", " or ").replace("/", " or ").replace("&", "and").replace(" + ", " and ")
    return " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in s.split())


def label_forms(a: dict[str, Any]) -> list[tuple[str, str]]:
    """(template_family, phrase) pairs derived from an action's label and menu path."""
    p = _lower_first(a.get("phrase") or S.clean_label(a.get("label", "")))
    if not p:
        return []
    words = p.lower().split()
    out: list[tuple[str, str]] = []
    first = words[0] if words else ""
    menu = a.get("menu", "")
    parent = (a.get("path") or [""])[0].lower()
    # "Install..." / "Remove..." submenus: label is the thing, the menu is the verb
    if menu.startswith(("install", "remove", "update")) and first not in VERBS:
        verb = menu.split(".")[0]
        out += [("menu-verb", f"{verb} {p}"), ("menu-verb-2", f"{verb} {p} for me")]
        return out
    if first in VERBS:
        out.append(("verb", p))
        out.append(("verb-plain", p.lower()))
    else:
        out += [(f"noun-{v.replace(' ', '-')}", f"{v} {p}") for v in NOUN_VERBS]
        if parent and parent not in p.lower() and parent not in ("go", "trigger", "setup"):
            out.append(("noun-path", f"open {parent} {p}"))
    if a.get("source") == "bind" and a.get("keys"):
        out.append(("keys", f"press {a['keys'].replace('+', ' ').lower()}"))
    return out


def fill_slots(a: dict[str, Any], rng: random.Random) -> list[tuple[str, dict[str, Any]]]:
    """Concrete slot values for a slotted action, with a phrase for each."""
    slots = a.get("slots") or {}
    if not slots:
        return [(a.get("phrase", ""), {})]
    out = []
    phrase = a.get("phrase") or a.get("label", "")
    for _ in range(6):
        vals: dict[str, Any] = {}
        say: dict[str, str] = {}
        for name, spec in slots.items():
            if spec.get("enum"):
                v = rng.choice(spec["enum"])
            elif spec.get("type") == "integer":
                v = rng.randint(int(spec.get("minimum", 0)), int(spec.get("maximum", 100)))
                if name == "pct":
                    v = rng.choice((10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100, v))
            elif name == "app":
                v = rng.choice(spec.get("examples") or ["firefox"])
            elif name == "url":
                v = rng.choice(DEMO_URLS)
            elif name == "query":
                v = rng.choice(DEMO_QUERIES)
            else:
                v = "x"
            vals[name] = v
            say[name] = (S.NUM_WORDS.get(v, str(v)) if isinstance(v, int) and rng.random() < 0.4 else str(v))
        text = phrase
        if "{n}" in a.get("label", "") and "{n}" not in text:
            text = a["label"].replace("{n}", "{n}")
            text = _lower_first(S.clean_label(text.replace("{n}", "NUMSLOT"))).replace("NUMSLOT", "{n}")
        try:
            text = text.format(**say)
        except (KeyError, IndexError):
            text = f"{text} {' '.join(say.values())}"
        out.append((text, vals))
    return out


def resolve_argv(a: dict[str, Any], slots: dict[str, Any]) -> list[str]:
    argv = list(a.get("argv") or [])
    vals = {k: str(v) for k, v in slots.items()}
    if a["id"] == "os.volume_step":
        vals["sign"] = "+" if slots.get("dir") == "up" else "-"
    if a["id"] == "os.mute":
        vals["v"] = "1" if slots.get("state") == "mute" else "0"
    if a["id"] == "os.radio":
        return (["nmcli", "radio", "wifi", str(slots.get("state"))] if slots.get("dev") == "wifi"
                else ["bluetoothctl", "power", str(slots.get("state"))])
    if a["id"] == "os.open_url":
        u = vals.get("url", "")
        vals["url"] = u if u.startswith("http") else "https://" + u
    if a["id"] == "os.web_search":
        vals["query"] = urllib.parse.quote_plus(vals.get("query", ""))
    out = []
    for t in argv:
        for k, v in vals.items():
            t = t.replace("{" + k + "}", v)
        out.append(t)
    return out


def synonym_variants(text: str, rng: random.Random) -> list[str]:
    out = []
    for rx, alts in SYNONYMS:
        if re.search(rx, text, re.I):
            out.append(re.sub(rx, rng.choice(alts), text, count=1, flags=re.I))
    return out


def asr_noise(text: str, rng: random.Random) -> str:
    t = text.lower()
    t = re.sub(r"[^\w\s'%-]", "", t)
    for w, alts in MISHEARINGS.items():
        if w in t and rng.random() < 0.5:
            t = t.replace(w, rng.choice(alts))
    t = re.sub(r"\b(\d{1,2})\b", lambda m: S.NUM_WORDS.get(int(m.group(1)), m.group(1)) if rng.random() < 0.5 else m.group(1), t)
    if rng.random() < 0.3:
        t = rng.choice(FILLERS) + t
    return re.sub(r"\s+", " ", t).strip()


def split_for(family: str, action_id: str) -> str:
    h = int(hashlib.sha1(f"{family}|{action_id}".encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 10 else "dev" if h < 20 else "train"


def utterances_for(a: dict[str, Any], rng: random.Random, per_action: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(text: str, family: str, slots: dict[str, Any], noise: bool) -> None:
        t = re.sub(r"\s+", " ", text).strip()
        key = t.lower()
        if not t or key in seen:
            return
        seen.add(key)
        rows.append({"text": t, "action_id": a["id"], "slots": slots, "argv": resolve_argv(a, slots),
                     "safety": a.get("safety", "safe"), "template": family, "split": split_for(family, a["id"]),
                     "noise": noise, "source": a.get("source", "")})

    if a.get("slots"):
        bases = [("slot", t, v) for t, v in fill_slots(a, rng)]
    else:
        bases = [(fam, t, {}) for fam, t in label_forms(a)]
    # Everyday phrasings first, so the per-action cap keeps them.
    nat: list[tuple[str, str, dict[str, Any]]] = []
    for text, fixed in NATURAL.get(a["id"], []):
        if "{app}" in text:
            for app in rng.sample(list((a.get("slots") or {}).get("app", {}).get("examples") or ["firefox"]), 2):
                nat.append(("natural", text.replace("{app}", app), {"app": app}))
        else:
            nat.append(("natural", text, dict(fixed)))
    if a.get("menu", "").startswith("install") and bases:
        thing = bases[0][1].split(" ", 1)[-1].replace(" for me", "")
        nat += [("natural-install", f"{v} {thing}", {}) for v in rng.sample(INSTALL_VERBS, 2)]
    bases = nat + bases
    cap = per_action + len(nat)
    for fam, base, slots in bases:
        add(base, fam, slots, False)
        if fam.startswith("natural"):
            pres = [p for p in PREFIXES if not (base.endswith("please") and p.strip().startswith("please"))]
            add(rng.choice(pres) + base, fam + "+prefix", slots, False)
            add(asr_noise(base, rng), fam + "+asr", slots, True)
            continue
        for pre in rng.sample(PREFIXES, 3):
            suf = rng.choice(SUFFIXES)
            if base.endswith(("for me", "please")) or (pre.startswith("please") and suf == " please"):
                suf = ""
            add(pre + base + suf, fam + "+prefix", slots, False)
        for v in synonym_variants(base, rng):
            add(v, fam + "+syn", slots, False)
        add(asr_noise(base, rng), fam + "+asr", slots, True)
        if len(rows) >= cap:
            break
    return rows[:cap]


# ---------------------------------------------------------------------------- optional local paraphraser
def local_paraphrases(text: str, url: str, model: str, n: int = 3, timeout: int = 20) -> list[str]:
    """Hook: ask a LOCAL OpenAI-compatible server for rewrites. Refuses anything but loopback."""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("paraphrase server must be on this computer (loopback)")
    body = {"model": model, "temperature": 0.8, "max_tokens": 120, "messages": [
        {"role": "system", "content": f"Rewrite the user's desktop command {n} different ways a person might say it. "
                                      "One per line, no numbering, keep the meaning exactly."},
        {"role": "user", "content": text}]}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        msg = json.loads(r.read())["choices"][0]["message"]["content"]
    return [ln.strip(" -•\t") for ln in msg.splitlines() if ln.strip()][:n]


def generate(out: pathlib.Path, *, per_action: int = 12, seed: int = 7,
             actions: Iterable[dict[str, Any]] | None = None,
             paraphrase_url: str = "", paraphrase_model: str = "") -> dict[str, Any]:
    rng = random.Random(seed)
    acts = list(actions) if actions is not None else S.load_all()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "actions.jsonl").open("w", encoding="utf-8") as f:
        for a in acts:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    (out / "intent_schema.json").write_text(json.dumps(S.intent_output_schema([a["id"] for a in acts]), indent=1))
    stats: dict[str, Any] = {"actions": len(acts), "utterances": 0, "by_split": {}, "by_source": {}, "noise": 0}
    with (out / "utterances.jsonl").open("w", encoding="utf-8") as f:
        for a in acts:
            rows = utterances_for(a, rng, per_action)
            if paraphrase_url and rows:
                for p in local_paraphrases(rows[0]["text"], paraphrase_url, paraphrase_model):
                    rows.append({**rows[0], "text": p, "template": "llm", "split": "train", "noise": False})
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats["utterances"] += 1
                stats["by_split"][r["split"]] = stats["by_split"].get(r["split"], 0) + 1
                stats["by_source"][r["source"]] = stats["by_source"].get(r["source"], 0) + 1
                stats["noise"] += int(r["noise"])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--per-action", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--paraphrase-url", default="")
    ap.add_argument("--paraphrase-model", default="default")
    a = ap.parse_args(argv)
    stats = generate(a.out, per_action=a.per_action, seed=a.seed,
                     paraphrase_url=a.paraphrase_url, paraphrase_model=a.paraphrase_model)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
