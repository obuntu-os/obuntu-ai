#!/usr/bin/env python3
"""Generate strictly decontaminated synthetic S1 training data:
  1. Colloquial & indirect everyday paraphrases for slotted OS actions and common desktop controls.
  2. Hard-negative lexical traps (negations, questions/mentions, past/reported speech, hypotheticals,
     dictation-of-commands, shared-word casual chat) built strictly from TRAIN-split actions using
     phrasing templates completely disjoint from tools/datasets/gen_voice_eval.py.
  3. Multi-step compound commands (routed to pilot, never single act).
  4. In-app near-miss contrasts (routed to pilot, never os.open_app / os.mute).

Decontamination: drops any candidate matching exact normalized text OR token-Jaccard >= 0.72 against
every --heldout directory (including EVAL_ONLY sets).

    python3 tools/datasets/gen_s1_synth.py \
        --data /root/obuntu-models/s1v3-data \
        --heldout /home/jordan/obuntu-models/s1-scratch/heldout \
        --heldout /root/obuntu-models/s1v3-data/real/eval \
        --heldout /home/jordan/obuntu-models/intent-kinds/heldout \
        --heldout /home/jordan/obuntu-models/voice-eval-s1 \
        --out /home/jordan/obuntu-models/s1-v4/synth_train.jsonl --seed 17
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
from typing import Any, Iterable

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decontam  # noqa: E402


# ---- Disjoint trap wrappers (none appear in tools/datasets/gen_voice_eval.py) -------------------------
NEG_WRAPS = [
    ("stop", "hold off, skip trying to {x}"),
    ("stop", "no need to {x} right now"),
    ("stop", "cancel that, avoid trying to {x}"),
    ("stop", "wait, better not {x}"),
    ("stop", "leave it alone, no {x}"),
    ("stop", "actually refrain from trying to {x}"),
    ("stop", "forget about trying to {x}"),
    ("answer", "please avoid attempting to {x}"),
    ("answer", "never try to {x} without asking"),
    ("answer", "we shouldn't {x} today"),
    ("answer", "definitely skip trying to {x}"),
    ("answer", "don't bother trying to {x}"),
    ("answer", "I'd rather we didn't {x}"),
    ("answer", "no, definitely avoid {x}"),
    ("answer", "do not attempt to {x} yet"),
    ("answer", "stop trying to {x} on your own"),
]

MENTION_WRAPS = [
    ("answer", "which shortcut lets me {x}"),
    ("answer", "is there a command to {x}"),
    ("answer", "where in the docs does it explain how to {x}"),
    ("answer", "does this desktop let users {x}"),
    ("answer", "could you describe how people {x}"),
    ("answer", "what keybinding is used to {x}"),
    ("answer", "why would someone need to {x}"),
    ("answer", "tell me the command line way to {x}"),
    ("answer", "can a shell script {x}"),
    ("answer", "is it possible on linux to {x}"),
    ("escalate", "explain the technical steps to {x}"),
    ("escalate", "compare the different ways to {x}"),
]

PAST_WRAPS = [
    ("answer", "earlier this morning I had to {x}"),
    ("answer", "a colleague suggested we {x} on the test box"),
    ("answer", "the guide advised admins to {x}"),
    ("answer", "someone on the forum said to {x}"),
    ("answer", "back on my old laptop I used to {x}"),
    ("answer", "the support ticket told them to {x}"),
    ("answer", "I overheard Alex mention trying to {x}"),
    ("answer", "we already tried to {x} an hour ago"),
    ("answer", "the script automatically tried to {x}"),
    ("answer", "during the demo she asked him to {x}"),
]

HYPO_WRAPS = [
    ("answer", "assuming I wanted to {x}, what happens"),
    ("answer", "in case I ever decide to {x}"),
    ("answer", "hypothetically, if someone were to {x}"),
    ("answer", "thinking aloud about whether to {x}"),
    ("answer", "debating whether it makes sense to {x}"),
    ("answer", "if a user tries to {x}, does it ask first"),
    ("answer", "theoretically, could an app {x}"),
    ("answer", "just wondering what happens when you {x}"),
]

DICTATE_WRAPS = [
    ("type", "write down the phrase {x}"),
    ("type", "type the sentence {x}"),
    ("type", "put the words {x} into the document"),
    ("type", "insert the text {x}"),
    ("type", "dictate {x}"),
    ("type", "draft a note saying {x}"),
]

CHAT_FRAMES = [
    ("answer", "I read a fascinating review about {n} online"),
    ("answer", "our designer spent hours tweaking {n} for the mockup"),
    ("answer", "why do modern laptops struggle with {n}"),
    ("answer", "everyone in the office keeps complaining about {n}"),
    ("answer", "this podcast episode is all about {n}"),
    ("answer", "the new update mentioned improvements to {n}"),
    ("answer", "my friend bought a book covering {n}"),
    ("escalate", "write a short paragraph comparing {n} across operating systems"),
    ("escalate", "summarise the history of {n} in computing"),
]

CHAT_TOPICS = [
    "audio volume controls", "screen brightness sensors", "dark mode design",
    "bluetooth headphones", "home wifi routers", "web browsers", "streaming music",
    "screen savers", "clipboard managers", "taking screenshots", "linux terminals",
    "desktop wallpapers", "notification fatigue", "keyboard shortcuts", "sleep schedules",
    "window tiling", "system updates", "battery life", "display scaling", "microphone quality",
]

CHAT_PLAIN = [
    ("answer", "the weather forecast looks pretty grim for the weekend"),
    ("answer", "what is the capital of New Zealand"),
    ("answer", "can you convert 18 degrees celsius to fahrenheit"),
    ("answer", "I forgot where I parked the car"),
    ("answer", "how many tablespoons are in half a cup"),
    ("answer", "who directed the original Blade Runner"),
    ("answer", "my coffee went cold while I was on that call"),
    ("answer", "what does HTTP 502 bad gateway mean"),
    ("answer", "thanks a lot, that sorted it out"),
    ("answer", "sounds good, speak to you later"),
    ("answer", "that documentary last night was brilliant"),
    ("answer", "I really ought to tidy up my desk"),
    ("answer", "is thirty minutes enough to roast carrots"),
    ("answer", "the buses have been running late all week"),
    ("answer", "how long does sourdough take to prove"),
    ("answer", "my neighbours are having their roof repaired"),
    ("escalate", "draft a polite email rescheduling Thursday's standup"),
    ("escalate", "help me debug a Python asyncio deadlock"),
    ("escalate", "give me three ideas for a quick weeknight dinner"),
    ("escalate", "explain how public key encryption works simply"),
]

# ---- Colloquial / indirect everyday paraphrases for slotted OS actions --------------------------------
COLLOQUIAL_ACTS: list[tuple[str, list[str]]] = [
    ("os.volume_step", [
        "crank the volume up", "bump the sound up a notch", "boost the audio a bit",
        "a little louder please", "make the sound louder", "raise the speaker volume",
        "pump the volume up", "sound up a bit", "nudge the volume higher",
        "turn the sound up a touch", "it's too quiet, turn it up", "hard to hear, volume up",
        "drop the volume a bit", "lower the sound please", "a little quieter please",
        "bring the audio down a notch", "dial the volume back", "turn the sound down a touch",
        "it's way too loud, turn it down", "ease off the volume", "softer audio please",
        "reduce speaker volume", "volume down a tad", "knock the volume down",
    ]),
    ("os.volume_set", [
        "put the audio at {n} percent", "set speakers to {n}%", "volume at {n} please",
        "change sound level to {n}", "make the volume {n} percent", "adjust volume to {n}",
        "audio level {n}%", "drop volume straight to {n}", "bring sound to {n} percent",
    ]),
    ("os.mute", [
        "kill the audio", "silence the speakers", "cut the sound", "shut off the sound",
        "mute everything please", "go silent", "hush the audio", "put sound on mute",
        "bring the sound back", "unmute speakers please", "restore the audio",
        "turn the sound back on", "take it off mute", "audio back on",
    ]),
    ("os.brightness", [
        "make the screen brighter", "boost display brightness", "turn up screen light",
        "screen is too dim, brighten it", "brighten the display a bit", "raise screen brightness",
        "dim the screen a bit", "lower display brightness", "screen is too bright, dim it",
        "turn down the screen glow", "make the display dimmer", "ease the brightness down",
    ]),
    ("os.theme_mode", [
        "switch into dark mode", "go dark mode please", "flip to dark appearance",
        "make the desktop dark", "put dark theme on", "enable night mode look",
        "switch into light mode", "go light mode please", "flip to light appearance",
        "make the desktop light", "put light theme on", "bright desktop mode please",
    ]),
    ("os.radio", [
        "switch wifi on", "enable wireless please", "connect wifi radio", "turn wireless back on",
        "kill the wifi", "shut off wireless", "disable wifi radio", "switch off wi-fi",
        "enable bluetooth radio", "switch bluetooth on", "power up bluetooth", "turn blue tooth on",
        "kill bluetooth", "shut off bluetooth", "disable blue tooth", "power down bluetooth",
    ]),
    ("os.media", [
        "pause the music", "pause playback please", "hold the track", "stop the song",
        "resume playback", "start the music again", "unpause the track", "continue playing",
        "next track please", "skip ahead a song", "jump to the next tune", "forward one track",
        "previous track please", "go back a song", "replay the last track", "back one song",
    ]),
    ("os.open_app", [
        "fire up {app}", "boot up {app}", "pop open {app}", "bring up {app} for me",
        "start up {app}", "open up {app} please", "launch the {app} app", "pull up {app}",
    ]),
    ("os.close_app", [
        "shut down {app}", "kill {app} please", "exit out of {app}", "terminate {app}",
        "close down {app}", "quit out of {app}", "dismiss {app}",
    ]),
    ("os.open_url", [
        "pull up {url} in the browser", "head over to {url}", "browse to {url}",
        "visit {url} please", "load {url}", "take me to {url}", "navigate to {url}",
    ]),
    ("os.web_search", [
        "look up {q} online", "search the web for {q}", "google {q} for me",
        "do a web search for {q}", "find {q} on the web", "search online for {q}",
    ]),
]

# Strictly exclude actor held-out apps (Anki, Blender, GIMP, Geany, Signal, VLC) and intent-kinds novel apps
SAFE_APPS = [
    "firefox", "terminal", "files", "calculator", "spotify", "thunderbird",
    "code", "obsidian", "libreoffice", "calendar", "notes", "chromium",
    "evince", "rhythmbox", "discord", "slack", "foot", "nautilus",
]

SAFE_URLS = [
    "github.com", "wikipedia.org", "stackoverflow.com", "kernel.org",
    "ubuntu.com", "python.org", "docs.rs", "mozilla.org", "news.ycombinator.com",
    "weather.com", "openstreetmap.org", "debian.org", "archlinux.org",
]

SAFE_QUERIES = [
    "ubuntu systemd timer syntax", "best sourdough bread recipe", "rust borrow checker guide",
    "train times from london to bristol", "python pathlib glob examples", "weather in manchester",
    "wayland screen recording tools", "how to tune a guitar", "local coffee roasters",
    "linux pipewire audio routing", "git rebase interactive cheat sheet", "docker rootless setup",
]

# ---- In-app actions (must route to pilot, NEVER os.open_app or os.mute) --------------------------------
IN_APP_PILOT = [
    "open a fresh tab in firefox", "close the current browser tab", "reopen the closed tab",
    "bookmark this webpage", "reload the current page", "switch to the third browser tab",
    "mute my microphone in the meeting", "leave the voice call", "raise my hand in the call",
    "reply to this email thread", "forward that message to finance", "archive the selected email",
    "star this message in the inbox", "mark all unread emails as read", "compose a new email",
    "open the command palette in code", "split the editor right", "toggle the sidebar panel",
    "format this source file", "go to definition of this symbol", "find all references here",
    "save the current spreadsheet", "insert a new row below", "sort this column ascending",
    "export this document as a pdf", "bold the highlighted paragraph", "undo the last edit",
    "zoom into the canvas", "duplicate the selected layer", "rename this folder in files",
    "create a new folder here", "sort files by modified date", "empty the trash folder",
    "add this track to my liked songs", "shuffle the current playlist", "turn on repeat one",
    "scroll down to the comments", "click the submit button", "fill in my shipping address",
    "copy the selected link", "paste without formatting", "select all items in the list",
]

MULTI_JOINERS = [
    "{a} and then {b}",
    "first {a}, then {b}",
    "{a} and after that {b}",
    "{a} followed by {b}",
    "could you {a} and also {b}",
    "once you {a}, go ahead and {b}",
]


def _base_phrase(text: str) -> str:
    t = text.lower().strip()
    for _ in range(2):
        t = re.sub(
            r"^(?:would you|could you|can you|will you|please|obuntu|hey obuntu|i'd like to|i want to|go ahead and|i need you to)\s+",
            "",
            t,
        )
        t = re.sub(r"\s+(?:please|now|for me|thanks|thank you|obuntu)$", "", t)
    return t.strip()


def _tokens(s: str) -> frozenset[str]:
    return frozenset(w for w in decontam.norm_text(s).split() if len(w) >= 2)


class StrictDecontam:
    """Exact normalized text + exact Jaccard near-duplicate filter using prefix-filtering."""

    def __init__(self, eval_dirs: Iterable[pathlib.Path], jaccard_thresh: float = 0.72):
        import math

        self.thresh = jaccard_thresh
        self.exact: set[str] = set()
        refs: list[frozenset[str]] = []
        seen_sets: set[frozenset[str]] = set()
        df: collections.Counter[str] = collections.Counter()
        for d in eval_dirs:
            if not d.exists():
                continue
            for row, _ in decontam._rows(d):
                for key in decontam.TEXT_KEYS:
                    v = row.get(key)
                    vals = [v] if isinstance(v, str) else (v if isinstance(v, list) else [])
                    for x in vals:
                        if not isinstance(x, str):
                            continue
                        n = decontam.norm_text(x)
                        if not n:
                            continue
                        self.exact.add(n)
                        ts = _tokens(n)
                        if len(ts) >= 3 and ts not in seen_sets:
                            seen_sets.add(ts)
                            refs.append(ts)
                            for tok in ts:
                                df[tok] += 1
        if not (0.0 < jaccard_thresh <= 1.0):
            raise ValueError(f"jaccard_thresh must be in (0, 1], got {jaccard_thresh}")
        self.df = df
        self.refs = refs
        # Prefix-filter index: for Jaccard >= t, |A & B| >= ceil(t * max(|A|, |B|)), so
        # sorting by global DF ascending and indexing the rarest (|B| - ceil(t*|B|) + 1) tokens
        # guarantees exact recall with 50x fewer stopword candidate checks. Subtracting 1e-12
        # before ceil avoids IEEE-754 rounding upward past exact boundary matches (e.g. 0.56*25).
        self.by_tok: dict[str, list[int]] = collections.defaultdict(list)
        for rid, ts in enumerate(refs):
            order = sorted(ts, key=lambda w: (df[w], w))
            min_inter = max(1, math.ceil(jaccard_thresh * len(order) - 1e-12))
            pref = len(order) - min_inter + 1
            for tok in order[: max(1, pref)]:
                self.by_tok[tok].append(rid)

    def hit(self, text: str) -> str | None:
        import math

        n = decontam.norm_text(text)
        if not n:
            return "empty"
        if n in self.exact:
            return "exact"
        ts = _tokens(n)
        m = len(ts)
        if m < 3:
            return None
        df = self.df
        order = sorted(ts, key=lambda w: (df.get(w, 0), w))
        min_ref = max(1, math.ceil(self.thresh * m - 1e-12))
        max_ref = math.floor(m / self.thresh + 1e-12)
        pref = m - min_ref + 1
        seen_ids: set[int] = set()
        for tok in order[: max(1, pref)]:
            for rid in self.by_tok.get(tok, ()):
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                ref = self.refs[rid]
                rl = len(ref)
                if rl < min_ref or rl > max_ref:
                    continue
                inter = len(ts & ref)
                if inter == 0:
                    continue
                jac = inter / (m + rl - inter)
                if jac >= self.thresh:
                    return f"jaccard:{jac:.2f}"
        return None


def make_row(text: str, route: str, intent: str = "none", perception: str = "none",
             job: str = "none", source: str = "s1_synth") -> dict[str, Any]:
    return {
        "text": text,
        "route": route,
        "perception": perception,
        "job": job,
        "intent": intent,
        "argv": None,
        "safety": "safe",
        "origin": source,
    }


def generate_rows(data_dir: pathlib.Path, seed: int = 17,
                  n_traps_per_wrap: int = 35, n_multistep: int = 600) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    acts = {
        json.loads(ln)["id"]: json.loads(ln)
        for ln in (data_dir / "actions/actions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    valid_intents = set(acts)
    train_utts = [
        json.loads(ln)
        for ln in (data_dir / "actions/utterances.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_bases = sorted({
        _base_phrase(u["text"])
        for u in train_utts
        if u.get("split") == "train"
        and not str(u.get("action_id", "")).startswith("bind.")
        and 4 <= len(_base_phrase(u["text"])) <= 55
    })
    rows: list[dict[str, Any]] = []

    # 1. Hard-negative lexical traps from TRAIN-split actions only
    for wraps, kind in (
        (NEG_WRAPS, "synth_neg"),
        (MENTION_WRAPS, "synth_mention"),
        (PAST_WRAPS, "synth_past"),
        (HYPO_WRAPS, "synth_hypo"),
        (DICTATE_WRAPS, "synth_dictate"),
    ):
        for route, tmpl in wraps:
            sample = rng.sample(train_bases, min(n_traps_per_wrap, len(train_bases)))
            for x in sample:
                job = "chat" if route == "escalate" else "none"
                rows.append(make_row(tmpl.format(x=x), route=route, intent="none", job=job, source=kind))

    # 2. Shared-word & plain casual conversation
    for route, frame in CHAT_FRAMES:
        for topic in CHAT_TOPICS:
            job = "chat" if route == "escalate" else "none"
            rows.append(make_row(frame.format(n=topic), route=route, intent="none", job=job, source="synth_chat"))
    for route, text in CHAT_PLAIN:
        job = "chat" if route == "escalate" else "none"
        rows.append(make_row(text, route=route, intent="none", job=job, source="synth_chat_plain"))

    # 3. Colloquial & indirect everyday paraphrases for slotted OS actions
    openers = ["", "please ", "can you ", "could you ", "hey obuntu ", "go ahead and ", "would you "]
    closers = ["", " please", " right now", " for me"]
    for aid, templates in COLLOQUIAL_ACTS:
        if aid not in valid_intents:
            continue
        for tmpl in templates:
            if "{n}" in tmpl:
                for n in rng.sample([10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 75, 80, 85, 90, 100], 6):
                    rows.append(make_row(tmpl.format(n=n), route="act", intent=aid, source="synth_colloquial"))
            elif "{app}" in tmpl:
                for app in rng.sample(SAFE_APPS, 6):
                    rows.append(make_row(tmpl.format(app=app), route="act", intent=aid, source="synth_colloquial"))
            elif "{url}" in tmpl:
                for url in rng.sample(SAFE_URLS, 5):
                    rows.append(make_row(tmpl.format(url=url), route="act", intent=aid, source="synth_colloquial"))
            elif "{q}" in tmpl:
                for q in rng.sample(SAFE_QUERIES, 5):
                    rows.append(make_row(tmpl.format(q=q), route="act", intent=aid, source="synth_colloquial"))
            else:
                rows.append(make_row(tmpl, route="act", intent=aid, source="synth_colloquial"))
                for _ in range(2):
                    op = rng.choice(openers)
                    cl = rng.choice(closers)
                    if cl.strip() and cl.strip() in tmpl:
                        cl = ""
                    if op.strip() and tmpl.startswith(op.strip()):
                        op = ""
                    t = (op + tmpl + cl).strip()
                    rows.append(make_row(t, route="act", intent=aid, source="synth_colloquial"))

    # 4. In-app near-miss contrasts -> pilot (atspi)
    for t in IN_APP_PILOT:
        rows.append(make_row(t, route="pilot", perception="atspi", intent="none", source="synth_inapp"))
        for op in rng.sample(["please ", "can you ", "could you ", "go ahead and "], 2):
            rows.append(make_row(op + t, route="pilot", perception="atspi", intent="none", source="synth_inapp"))

    # 5. Multi-step compound commands -> pilot (atspi)
    short_bases = [b for b in train_bases if len(b.split()) <= 5]
    if len(short_bases) >= 2:
        for _ in range(n_multistep):
            a, b = rng.sample(short_bases, 2)
            j = rng.choice(MULTI_JOINERS)
            rows.append(make_row(j.format(a=a, b=b), route="pilot", perception="atspi", intent="none", source="synth_multistep"))

    rng.shuffle(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v3-data"))
    ap.add_argument("--heldout", type=pathlib.Path, action="append", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--traps-per-wrap", type=int, default=35)
    ap.add_argument("--multistep", type=int, default=600)
    ap.add_argument("--jaccard", type=float, default=0.72)
    a = ap.parse_args(argv)

    decontam.guard_paths([a.data])
    raw = generate_rows(a.data, seed=a.seed, n_traps_per_wrap=a.traps_per_wrap, n_multistep=a.multistep)
    filt = StrictDecontam(a.heldout, jaccard_thresh=a.jaccard)

    seen_norm: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = collections.Counter()
    by_origin: dict[str, int] = collections.Counter()
    by_route: dict[str, int] = collections.Counter()
    for r in raw:
        n = decontam.norm_text(r["text"])
        if n in seen_norm:
            dropped["dup"] += 1
            continue
        why = filt.hit(r["text"])
        if why:
            dropped[why.split(":")[0]] += 1
            continue
        seen_norm.add(n)
        kept.append(r)
        by_origin[r["origin"]] += 1
        by_route[r["route"]] += 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "raw": len(raw),
        "kept": len(kept),
        "dropped": dict(dropped),
        "by_origin": dict(sorted(by_origin.items())),
        "by_route": dict(sorted(by_route.items())),
        "heldout": [str(p) for p in a.heldout],
        "jaccard": a.jaccard,
        "seed": a.seed,
    }
    a.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
