#!/usr/bin/env python3
"""gen_router: training data for Obuntu's "System 1" decision/router model (CPU only, no LLM).

    python3 tools/datasets/gen_router.py --actions DIR_FROM_gen_actions --out DIR [--seed 7] [--tasks 600]

Every request (typed in Super+A, spoken to Obuntu Voice, or a Pilot goal) is routed first by a tiny
model that must answer in a few milliseconds with:

  {"route": "act" | "type" | "answer" | "describe" | "ground" | "pilot" | "escalate" | "stop",
   "action": {"id": "<action id>", "slots": {...}} | null,    # only for route "act"
   "confirm": bool,                                           # act, but ask the person first
   "needs_screen": bool,                                      # must the screen be looked at?
   "perception": "none" | "atspi" | "vision",                 # cheapest sufficient look (AT-SPI first)
   "job": null | "fast" | "chat" | "smart" | "deep" | "coding" | "summarize"}  # ai.orchestrator job

Route meanings:
  act       a known Obuntu action (menu / bind / CLI / quick action): run it directly
  type      dictation: type the words into the focused field
  answer    a short question a small local model (or a local fact: time, battery) can answer
  describe  read / summarise / explain what is on screen (AT-SPI text first, vision for pictures)
  ground    one on-screen target ("click the blue Save button"): grounding model, AT-SPI first
  pilot     a multi-step desktop task: the computer-use policy loop (Pilot)
  escalate  needs a big model: coding, research, long writing -> ai.orchestrator.choose(job)
  stop      stop / cancel / never mind

Inputs: utterances.jsonl from gen_actions (for "act") plus templated dictation, questions,
on-screen requests and synthetic multi-step tasks built from the same action schema and app list.
Writes router.jsonl and router_stats.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import obuntu_schema as S  # noqa: E402

ROUTES = ("act", "type", "answer", "describe", "ground", "pilot", "escalate", "stop")
PERCEPTION = ("none", "atspi", "vision")

DICTATION = (
    "thanks for the update i'll have a look this afternoon", "see you at the meeting tomorrow",
    "hi sam just checking you got my email about the invoice", "the quarterly numbers look good overall",
    "i think we should move the launch to next week", "please find attached the revised draft",
    "sorry i'm running about ten minutes late", "can we open the discussion with the budget",
    "kind regards from the team", "let's switch the venue to the larger room", "i'll close the ticket once it's merged",
    "remember to turn off the heating before you leave", "we need to install the new shelves on friday",
)
QUESTIONS_LOCAL = (
    ("what time is it", None), ("what's the date today", None), ("how much battery have i got", None),
    ("how much disk space is free", None), ("what's my ip address", None), ("is wifi connected", None),
    ("which workspace am i on", None), ("how many updates are waiting", None),
    ("what is the capital of france", "fast"), ("how many grams in a pound", "fast"),
    ("what does cpu stand for", "fast"), ("convert 30 celsius to fahrenheit", "fast"),
)
DESCRIBE_TEXT = (
    "read this page to me", "summarise this article", "what does this error say", "read the selected text",
    "what's in this window", "summarise my notifications", "what is this dialog asking me",
    "explain this message", "read out the last email",
)
DESCRIBE_VISION = (
    "what's in this picture", "describe this image", "what does this chart show", "what am i looking at",
    "what colour is the logo", "is there anything wrong with this screenshot",
)
GROUND = (
    "click the save button", "press the blue ok button", "click on settings", "tick the remember me box",
    "click the second result", "close this popup", "click next", "hit cancel", "click the search field",
    "select the downloads folder", "click accept", "open the file menu",
)
ESCALATE = (
    ("write a python script that renames my photos by date", "coding"),
    ("refactor this function to be async", "coding"), ("fix the failing test in my project", "coding"),
    ("plan a three day trip to edinburgh", "smart"), ("compare these two job offers in detail", "deep"),
    ("research the best laptop for machine learning under two thousand pounds", "deep"),
    ("draft a cover letter for a data analyst role", "chat"), ("explain quantum entanglement simply", "chat"),
    ("summarise this long pdf report into key points", "summarize"),
)
STOP = ("stop", "cancel", "never mind", "stop that", "cancel that", "forget it", "abort", "that's enough")
TASK_TEMPLATES = (
    "open {app} and search for {q}", "find the file {f} in downloads and rename it to {f2}",
    "reply to the last email in thunderbird saying {msg}", "make a new folder called {f2} on the desktop",
    "add an event called {msg} to my calendar for tomorrow at {h}", "turn on dark mode and then open {app}",
    "download the latest release from github.com and open it", "copy the text from this page into a new note",
    "move all the screenshots from pictures into a folder called {f2}", "open {app} then switch to workspace {n}",
    "fill in this form with my name and work email", "attach {f} to a new email to sam",
    "change my wallpaper then switch to the {theme} theme", "set a reminder for {h} to {msg}",
)
# Compositional sets: (frames x fillers) so non-"act" routes get hundreds of varied rows; family = filler.
DICT_OPEN = ("", "hi team ", "hello ", "morning all ", "thanks ", "just a quick note ", "so ", "also ")
DICT_BODY = ("the report is nearly finished", "we should meet on wednesday instead", "i've pushed the fix to the branch",
             "the client liked the second design", "let me know if the numbers look wrong", "i'm working from home today",
             "the train was delayed again", "can we keep the agenda short", "the invoice has been paid",
             "i'll send the slides after lunch", "the server needs a restart tonight", "my laptop battery died earlier",
             "the kids loved the museum", "dinner is at seven", "i picked up milk and bread",
             "please review the draft before friday", "the tests pass on my machine", "we hit the target this month",
             "it rained all weekend", "the meeting notes are in the shared folder", "i agree with the proposal",
             "the deadline moved to the end of the month", "thanks for covering for me", "happy birthday hope it's a good one")
DICT_CLOSE = ("", " thanks", " cheers", " speak soon", " best wishes")
GROUND_VERB = ("click", "press", "tap", "hit", "select", "choose", "click on", "push")
GROUND_TARGET = ("the save button", "ok", "cancel", "next", "the back arrow", "the close button", "the first link",
                 "the second result", "the search box", "the settings icon", "the blue button", "submit",
                 "the checkbox next to remember me", "the download button", "the menu in the corner", "accept all",
                 "the play button", "the bell icon", "the plus button", "the dropdown")
DESC_VERB = ("read", "summarise", "explain", "tell me about", "what does it say in", "read out")
DESC_OBJ = ("this page", "this window", "the error message", "this dialog", "the selected text", "this email",
            "my notifications", "this document", "this popup", "the terminal output", "this table", "the warning")
VIS_OBJ = ("this picture", "this image", "this chart", "this photo", "this diagram", "the graph on screen",
           "this screenshot", "the video frame", "this logo", "this map")
VIS_VERB = ("describe", "what's in", "what is shown in", "explain", "what colour is", "how many people are in")
ESC_VERB = ("write", "draft", "research", "plan", "compare", "analyse", "design", "debug", "refactor", "explain in depth")
ESC_OBJ = (("a python script to sort my photos", "coding"), ("a bash script to back up my documents", "coding"),
           ("the failing unit tests in this repo", "coding"), ("a rust function that parses json", "coding"),
           ("a two week trip to japan", "smart"), ("the pros and cons of heat pumps", "deep"),
           ("a cover letter for a teaching job", "chat"), ("a business plan for a coffee cart", "deep"),
           ("the history of the roman empire", "chat"), ("a weekly meal plan", "smart"),
           ("the differences between three mortgage offers", "deep"), ("a long reply to this complaint", "chat"),
           ("a react component for a login form", "coding"), ("why my docker build is slow", "coding"),
           ("a sql query that finds duplicate customers", "coding"), ("a revision timetable for my exams", "smart"),
           ("an essay on climate policy", "chat"), ("the best electric car for a family of five", "deep"),
           ("a wedding speech for my brother", "chat"), ("a migration plan from mysql to postgres", "coding"),
           ("a marketing email for our new product", "chat"), ("the main arguments in this research paper", "summarize"),
           ("a fitness plan for running a marathon", "smart"), ("a regex that validates uk postcodes", "coding"))
Q_FRAMES = ("what is {x}", "how many {x}", "who invented {x}", "what does {x} mean", "how do you spell {x}")
Q_FILL = ("a megabyte", "days in a leap year", "the telephone", "ubuntu", "necessary", "the speed of light",
          "a kilometre in miles", "the boiling point of water", "rsvp", "photosynthesis")
STOP_MORE = ("stop it", "cancel please", "no stop", "abort that", "never mind thanks", "hold on stop", "quit that",
             "don't do that", "stop listening", "cancel the task")
FILES = ("report.pdf", "notes.txt", "invoice-0423.pdf", "photo.jpg", "budget.xlsx")
MSGS = ("sounds good", "team standup", "call the dentist", "thanks i'll take a look", "project review")


def split_for(text: str) -> str:
    h = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 10 else "dev" if h < 20 else "train"


def row(text: str, route: str, *, action: dict[str, Any] | None = None, confirm: bool = False,
        needs_screen: bool = False, perception: str = "none", job: str | None = None, origin: str = "",
        family: str = "") -> dict[str, Any]:
    """`family` = the template/base phrase: all variants of one family land in the same split (no leakage)."""
    assert route in ROUTES and perception in PERCEPTION
    return {"text": text, "route": route, "action": action, "confirm": confirm, "needs_screen": needs_screen,
            "perception": perception, "job": job, "origin": origin, "split": split_for(family or text)}


def act_rows(utterances: pathlib.Path, rng: random.Random, limit_per_action: int = 4) -> list[dict[str, Any]]:
    by_action: dict[str, list[dict[str, Any]]] = {}
    with utterances.open(encoding="utf-8") as f:
        for ln in f:
            u = json.loads(ln)
            by_action.setdefault(u["action_id"], []).append(u)
    out = []
    for aid, us in by_action.items():
        for u in rng.sample(us, min(limit_per_action, len(us))):
            r = row(u["text"], "act", action={"id": aid, "slots": u.get("slots") or {}},
                    confirm=u.get("safety") != "safe", origin="gen_actions")
            r["split"] = u.get("split", r["split"])  # keep gen_actions' template-family split
            out.append(r)
    return out


def task_rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    apps = S.known_apps()
    themes = S.theme_names() or ["nord"]
    out = []
    for _ in range(n):
        tpl = rng.choice(TASK_TEMPLATES)
        t = tpl.format(app=rng.choice(apps), q=rng.choice(("rust tutorials", "weather", "bus times")),
                                             f=rng.choice(FILES), f2=rng.choice(("archive", "final", "2026", "taxes")),
                                             msg=rng.choice(MSGS), h=rng.choice(("9am", "3pm", "half five")),
                                             n=rng.randint(1, 9), theme=rng.choice(themes))
        # multi-step GUI work: AT-SPI first; the policy may still ask for a screenshot later
        out.append(row(t, "pilot", needs_screen=True, perception="atspi", origin="task-template", family=tpl))
    return out


CHAIN_JOIN = (" and then ", " then ", " and ", ", after that ", " and also ", " once that's done ")


def chain_rows(utterances: pathlib.Path, rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Multi-step requests made of 2-3 real single actions ("turn on dark mode and then open files"):
    they must go to Pilot, never run as one action. Split by the first action id, so test chains start
    with actions whose chains were never seen in training."""
    by_action: dict[str, list[dict[str, Any]]] = {}
    with utterances.open(encoding="utf-8") as f:
        for ln in f:
            u = json.loads(ln)
            if not u.get("noise") and len(u["text"].split()) <= 8:
                by_action.setdefault(u["action_id"], []).append(u)
    ids = sorted(by_action)
    out = []
    for _ in range(n):
        k = 3 if rng.random() < 0.25 else 2
        picks = rng.sample(ids, k)
        parts = [re.sub(r"^(?:please|can you|could you|hey obuntu|obuntu|would you|go ahead and|i want to|i'd like to)\s+",
                        "", rng.choice(by_action[i])["text"]) for i in picks]
        text = parts[0]
        for p_ in parts[1:]:
            text += rng.choice(CHAIN_JOIN) + p_
        out.append(row(text, "pilot", needs_screen=True, perception="atspi", origin="chain", family=picks[0]))
    return out


def generate(actions_dir: pathlib.Path, out: pathlib.Path, *, seed: int = 7, tasks: int = 600) -> dict[str, Any]:
    rng = random.Random(seed)
    rows = act_rows(actions_dir / "utterances.jsonl", rng)
    rows += chain_rows(actions_dir / "utterances.jsonl", rng, tasks)
    pre = ("", "please ", "hey obuntu ", "can you ")
    for t in DICTATION:
        rows.append(row(t, "type", origin="dictation", family=t))
        rows.append(row(t.capitalize() + ".", "type", origin="dictation", family=t))
    for q, job in QUESTIONS_LOCAL:
        for p in pre[:3]:
            rows.append(row(p + q, "answer", job=job, origin="question", family=q))
    for t in DESCRIBE_TEXT:
        for p in pre:
            rows.append(row(p + t, "describe", needs_screen=True, perception="atspi", job="summarize", origin="describe",
                            family=t))
    for t in DESCRIBE_VISION:
        for p in pre:
            rows.append(row(p + t, "describe", needs_screen=True, perception="vision", job="fast", origin="describe",
                            family=t))
    for t in GROUND:
        for p in pre:
            rows.append(row(p + t, "ground", needs_screen=True, perception="atspi", origin="ground", family=t))
    for t, job in ESCALATE:
        for p in pre:
            rows.append(row(p + t, "escalate", job=job, origin="escalate", family=t))
    for t in STOP + STOP_MORE:
        rows.append(row(t, "stop", origin="stop", family=t))
    for body in DICT_BODY:
        for _ in range(6):
            t = rng.choice(DICT_OPEN) + body + rng.choice(DICT_CLOSE)
            rows.append(row(t, "type", origin="dictation", family=body))
    for tgt in GROUND_TARGET:
        for v in rng.sample(GROUND_VERB, 4):
            rows.append(row(f"{rng.choice(pre)}{v} {tgt}", "ground", needs_screen=True, perception="atspi",
                            origin="ground", family=tgt))
    for obj in DESC_OBJ:
        for v in rng.sample(DESC_VERB, 4):
            rows.append(row(f"{rng.choice(pre)}{v} {obj}", "describe", needs_screen=True, perception="atspi",
                            job="summarize", origin="describe", family=obj))
    for obj in VIS_OBJ:
        for v in rng.sample(VIS_VERB, 4):
            rows.append(row(f"{rng.choice(pre)}{v} {obj}", "describe", needs_screen=True, perception="vision",
                            job="fast", origin="describe", family=obj))
    for obj, job in ESC_OBJ:
        for v in rng.sample(ESC_VERB, 4):
            rows.append(row(f"{rng.choice(pre)}{v} {obj}", "escalate", job=job, origin="escalate", family=obj))
    for x in Q_FILL:
        for fr in rng.sample(Q_FRAMES, 3):
            rows.append(row(fr.format(x=x), "answer", job="fast", origin="question", family=x))
    rows += task_rows(rng, tasks)
    # de-duplicate on text (first label wins: actions before templates)
    seen: set[str] = set()
    uniq = []
    for r in rows:
        k = r["text"].lower().strip()
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rng.shuffle(uniq)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "router.jsonl").open("w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats: dict[str, Any] = {"rows": len(uniq), "by_route": {}, "by_split": {}}
    for r in uniq:
        stats["by_route"][r["route"]] = stats["by_route"].get(r["route"], 0) + 1
        stats["by_split"][r["split"]] = stats["by_split"].get(r["split"], 0) + 1
    (out / "router_schema.json").write_text(json.dumps(router_output_schema(), indent=1))
    (out / "router_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def router_output_schema() -> dict[str, Any]:
    return {
        "title": "ObuntuRoute", "type": "object", "additionalProperties": False,
        "required": ["route", "action", "confirm", "needs_screen", "perception", "job"],
        "properties": {
            "route": {"enum": list(ROUTES)},
            "action": {"anyOf": [{"type": "null"}, {"type": "object", "required": ["id", "slots"],
                                                     "properties": {"id": {"type": "string"}, "slots": {"type": "object"}}}]},
            "confirm": {"type": "boolean"}, "needs_screen": {"type": "boolean"},
            "perception": {"enum": list(PERCEPTION)},
            "job": {"enum": [None, "fast", "chat", "smart", "deep", "coding", "summarize"]},
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actions", required=True, type=pathlib.Path, help="output dir of gen_actions")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tasks", type=int, default=600)
    a = ap.parse_args(argv)
    print(json.dumps(generate(a.actions, a.out, seed=a.seed, tasks=a.tasks)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
