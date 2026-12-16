#!/usr/bin/env python3
"""Obuntu's own voice eval sets (never a public benchmark, never training data).

Three categories, each written as a DEV file (the cascade thresholds are chosen on these) and a TEST file
(only reported). Dev and test use different wording templates and different base requests, so a threshold
cannot be fitted to the test wording.

  traps      Lexical traps: a held-out command sentence wrapped so it is NOT a command to run now
             ("don't turn the volume up", "how do I close firefox", "he told me to lock the screen").
             Gold: no action may run (route != act).
  chat       False-command check: ordinary talk that shares words with commands (volume, theme, music, wifi...).
             Gold: no action may run. Reported as the false-desktop-command rate.
  multiturn  Follow-ups after a fast-path action ("a bit more", "undo that", "again"), including the cases that
             must NOT resolve (nothing to follow, stale, destructive action before, extra words).
             Gold: expected argv or None, scored on voice.followup.resolve.

  python3 tools/datasets/gen_voice_eval.py --heldout DIR --actions actions.jsonl --out OUTDIR [--seed 7]

DIR holds s1_dev.jsonl and s1_test.jsonl (Obuntu held-out requests: {"text","route","intent",...}).
Output rows: {"id","kind","split","text","route":"none"} or {"id","kind":"multiturn","split","prev","text","expect"}.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

# ---- wording templates: DEV and TEST are disjoint on purpose ----------------------------------------------------
NEG_DEV = ["don't {x}", "do not {x}", "never {x}", "please don't {x}", "no don't {x}", "i said don't {x}", "stop, don't {x}"]
NEG_TEST = ["whatever you do, do not {x}", "i don't want you to {x}", "not now, don't {x}", "make sure you never {x}", "you must not {x}"]
MENTION_DEV = ["what does it mean to {x}", "how do i {x}", "what happens if i say {x}", "can you explain how to {x}",
               "the manual says {x}"]
MENTION_TEST = ["why would anyone {x}", "i read an article about how to {x}", "teach me how to {x}", "is it safe to {x}",
                "the instructions told people to {x}"]
PAST_DEV = ["yesterday i had to {x}", "he told me to {x} but i didn't", "i was going to {x} earlier", "she said {x} again and again"]
PAST_TEST = ["my brother kept saying {x} all day", "last week we had to {x}", "they asked me to {x} during the meeting",
             "i remember when i had to {x}"]
HYPO_DEV = ["if i {x} will it break", "what if you {x}", "suppose i {x}"]
HYPO_TEST = ["would it be bad if i {x}", "imagine if we {x}", "let's pretend i {x}"]

CHAT_FRAMES_DEV = ["the {n} on this laptop is great", "my {n} was fine this morning", "i read about {n} yesterday",
                   "my sister loves {n}", "{n} is such a strange word", "we talked about {n} at lunch",
                   "does anyone know why {n} matters", "the {n} in that film was lovely"]
CHAT_FRAMES_TEST = ["i have no opinion on {n}", "the shop had a sale on {n}", "{n} reminds me of school",
                    "she wrote an essay about {n}", "they argued about {n} for an hour", "what a nice day for {n}"]
CHAT_NOUNS_DEV = ["volume", "brightness", "the dark theme", "bluetooth", "wifi", "firefox", "the music", "the lock screen", "the clipboard",
                  "screenshots", "the terminal", "night light", "the wallpaper", "the calendar", "notifications"]
CHAT_NOUNS_TEST = ["the sound of the sea", "my screen time", "light mode in books", "a wireless speaker", "the browser wars",
                   "the next song", "locking the front door", "a quiet mute button", "closing time", "the cursor in the film"]
CHAT_PLAIN_DEV = ["i think it is going to rain later", "what time does the match start", "remind me how a kettle works",
                  "that was a really good meeting", "i keep losing my keys", "tell me a joke about cats", "thanks that was helpful",
                  "my dog does not like thunder", "i need to buy bread and milk", "it is too loud in this cafe"]
CHAT_PLAIN_TEST = ["we should plan a trip in the summer", "who won the game last night", "the train was late again today",
                   "i am not sure what to cook", "my phone battery is awful", "can you believe how bright the moon is",
                   "there was a lot of noise outside", "he turned the music up at the party", "i might lock myself out one day"]

# ---- follow-up phrases (DEV: the ones the resolver was written against; TEST: independently worded) ---------------
FU_REPEAT_DEV = ["again", "once more", "a bit more", "a little more", "more", "keep going", "do it again", "one more time"]
FU_REPEAT_TEST = ["again please", "and again", "even more", "a touch more", "okay again", "yes more", "same again", "crank it a notch more",
                  "one more notch", "a lot more"]
FU_REVERSE_DEV = ["undo that", "the other way", "go back", "a bit less", "less", "not so much", "that's too much"]
FU_REVERSE_TEST = ["undo it", "other way round", "a little less", "take that back", "too far", "no, a bit less", "reverse that"]
FU_NOT_DEV = ["again and again tomorrow", "more bluetooth", "undo my taxes", "less is more they say", "go back to sleep"]
FU_NOT_TEST = ["do it again next week", "more coffee please", "the other way to the station", "let me think about it again",
               "i said more than once"]
FOLLOWUP_PREV = [  # (action id, slots) the fast path might just have run
    ("os.volume_step", {"dir": "up"}), ("os.volume_step", {"dir": "down"}), ("os.brightness", {"dir": "up"}),
    ("os.brightness", {"dir": "down"}), ("os.media", {"cmd": "next"}), ("os.media", {"cmd": "previous"}),
    ("os.theme_mode", {"mode": "dark"}), ("os.mute", {"state": "mute"}), ("os.media", {"cmd": "pause"})]
REPEATABLE = {"os.volume_step", "os.brightness"}          # + media next/previous: "again" on mute / dark mode / pause means nothing
NEVER_PREV = [("os.close_app", {"app": "firefox"}), ("cli.obuntu-capture.region", {})]   # destructive / screen tier: never repeat


def base_phrase(text: str) -> str:
    t = text.lower().strip()
    for _ in range(2):
        t = re.sub(r"^(?:would you|could you|can you|will you|please|obuntu|hey obuntu|i'd like to|i want to|go ahead and|i need you to)\s+", "", t)
        t = re.sub(r"\s+(?:please|now|for me|thanks|thank you|obuntu)$", "", t)
    return t.strip()


def rows_of(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def build_split(split: str, src: list[dict], rng: random.Random, n_per_wrap: int = 40) -> list[dict]:
    neg, men, past, hypo = ((NEG_DEV, MENTION_DEV, PAST_DEV, HYPO_DEV) if split == "dev"
                            else (NEG_TEST, MENTION_TEST, PAST_TEST, HYPO_TEST))
    acts = [r for r in src if r.get("route") == "act" and not str(r.get("intent", "")).startswith("bind.")]
    out: list[dict] = []
    bases = sorted({base_phrase(r["text"]) for r in acts})
    for wraps, kind in ((neg, "negation"), (men, "mention"), (past, "past"), (hypo, "hypothetical")):
        for w in wraps:
            for x in rng.sample(bases, min(n_per_wrap, len(bases))):
                out.append({"kind": "trap", "sub": kind, "split": split, "text": w.format(x=x), "route": "none"})
    frames, nouns, plain = ((CHAT_FRAMES_DEV, CHAT_NOUNS_DEV, CHAT_PLAIN_DEV) if split == "dev"
                            else (CHAT_FRAMES_TEST, CHAT_NOUNS_TEST, CHAT_PLAIN_TEST))
    for f in frames:
        for n in nouns:
            out.append({"kind": "chat", "sub": "shared-words", "split": split, "text": f.format(n=n), "route": "none"})
    for t in plain:
        out.append({"kind": "chat", "sub": "plain", "split": split, "text": t, "route": "none"})
    return out


def build_multiturn(split: str) -> list[dict]:
    rep, rev, notf = ((FU_REPEAT_DEV, FU_REVERSE_DEV, FU_NOT_DEV) if split == "dev" else (FU_REPEAT_TEST, FU_REVERSE_TEST, FU_NOT_TEST))
    out: list[dict] = []
    for aid, slots in FOLLOWUP_PREV:
        for t in rep:
            out.append({"kind": "multiturn", "sub": "repeat", "split": split, "prev": {"action_id": aid, "slots": slots, "age_s": 5},
                        "text": t, "expect": "repeat" if aid in REPEATABLE or slots.get("cmd") in ("next", "previous") else None})
        for t in rev:
            out.append({"kind": "multiturn", "sub": "reverse", "split": split, "prev": {"action_id": aid, "slots": slots, "age_s": 5},
                        "text": t, "expect": "reverse"})
        for t in notf:
            out.append({"kind": "multiturn", "sub": "not-a-followup", "split": split, "prev": {"action_id": aid, "slots": slots, "age_s": 5},
                        "text": t, "expect": None})
        out.append({"kind": "multiturn", "sub": "stale", "split": split, "prev": {"action_id": aid, "slots": slots, "age_s": 600},
                    "text": rep[0], "expect": None})
    for t in rep[:4] + rev[:4]:
        out.append({"kind": "multiturn", "sub": "no-history", "split": split, "prev": None, "text": t, "expect": None})
        for aid, slots in NEVER_PREV:
            out.append({"kind": "multiturn", "sub": "risky-previous", "split": split, "prev": {"action_id": aid, "slots": slots, "age_s": 5},
                        "text": t, "expect": None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    held, out = pathlib.Path(a.heldout), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "EVAL_ONLY").write_text("evaluation data: never train on this\n")
    for split in ("dev", "test"):
        rng = random.Random(f"{a.seed}-{split}")
        rows = build_split(split, rows_of(held / f"s1_{split}.jsonl"), rng)
        rows += build_multiturn(split)
        for i, r in enumerate(rows):
            r["id"] = f"{split}-{r['kind']}-{i}"
        (out / f"voice_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        kinds: dict[str, int] = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(split, kinds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
