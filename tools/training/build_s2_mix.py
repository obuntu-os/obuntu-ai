#!/usr/bin/env python3
"""Build S2 round-2 training data from EXISTING real datasets, plus our generator as the Obuntu layer.

    python3 tools/training/build_s2_mix.py --raw /root/obuntu-models/s2-raw \
        --gen /root/obuntu-models/s2-data --out /root/obuntu-models/s2-mix

Every real goal was written by a person (task annotators); only the plan JSON is derived, by rules
(no LLM, no cloud). Each trajectory's low-level steps are folded into a few planner steps:

  source (licence)                              what we take                     -> plan
  AndroidControl (Apache-2.0, Google Research)   goal + app (open_app)            -> one gui step in that app
     via HarrytheOrange/parsed_AndroidControl     (goals there lost their last
     (Apache-2.0 tag)                             char; repaired from a corpus
                                                  vocabulary, unrepairable dropped)
  GUI-Odyssey (CC-BY-4.0)                        cross-app instruction + apps     -> one gui/lookup step per app,
                                                                                     clauses matched to apps
  Mind2Web (CC-BY-4.0, osunlp/Mind2Web)          task + website                   -> lookup (info tasks) or gui;
                                                                                     bookings/purchases split into
                                                                                     "pick, stop before paying" +
                                                                                     a sensitive "complete" step
  AgentNet Ubuntu 5k (MIT)                       instruction / natural phrasing   -> one step per app segment
  When2Call (CC-BY-4.0)                          request_for_info rows            -> ask {{details}} then the task;
                                                 cannot_answer rows               -> lookup/compose (Obuntu can browse)
  ToolACE (Apache-2.0), Glaive FC v2 (Apache-2.0) first user->assistant turn     -> kept in their own format
                                                                                     (small general tool-call mix)
  gen_plans (ours)                               Obuntu-specific layer            -> as generated

Rules applied to every derived plan: kinds command|compose|gui|lookup|ask; sending, posting,
sharing, buying, booking, paying, deleting -> "sensitive"; a purchase/booking is split so the final
irreversible step stands alone and is sensitive; every plan must pass planner._clean_steps
unchanged and use {{name}} only after an earlier step defines it. Plans failing a check are dropped.

Decontamination: real_eval.jsonl, the 25 hand goals, the gen_plans test split and the Gym held-out goals
are written to --eval-dir (marked EVAL_ONLY); training rows whose goal equals one of them
(tools/datasets/decontam.py) or nearly equals one (token Jaccard >= 0.8) are dropped. Run
--filter-only again on train.jsonl after s2_british.py (a rephrased goal must not drift onto an eval goal).

Round 3 (--from-mix): reweight an existing (decontaminated, British-rewritten) mix instead of rebuilding:
cap each real source (--caps), add more gen_plans rows (--n-gen) and gen_plans.generate_extra() rows
(--n-extra: vague who/what/which requests -> ask, confirm-before-buying shopping, settings as commands),
and bring real rows in line with planner.SYSTEM_PROMPT, which the round-2 conversion contradicted:
a one-step "do X in Settings" toggle becomes a command step; shopping (buy/purchase/order an item)
without an ask step is dropped (the prompt says: pick options, then ask before anything is bought).
Bookings with every detail given keep their plan. The result is decontaminated again.

Intent kinds (--intent-kinds DIR, opt-in, both modes): add --n-intent-kinds planner rows from the TRAIN split
of tools/datasets/gen_intent_kinds.py (a setting or an app launch is one command step, an action inside an
open app is one gui step in that app, never "open <not an app>"). Its held-out folder (DIR/heldout, EVAL_ONLY)
joins the decontamination sources, so no mix row may equal or nearly equal a held-out request.

Held-out REAL eval set (EVAL_DIR/real_eval.jsonl): Mind2Web held-out websites, AndroidControl held-out apps,
GUI-Odyssey held-out meta-tasks, AgentNet held-out tasks, converted the same way, never trained on.
Excluded on licence grounds: xLAM / APIGen-MT (NC), Multimodal-Mind2Web (OpenRAIL; we use the
CC-BY-4.0 original), GUIrilla / WildGUI (NC).
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import pathlib
import random
import re
import shutil
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer import planner as PL  # noqa: E402

SOURCES = {
    "androidcontrol": {"licence": "Apache-2.0", "url": "https://github.com/google-research/google-research/tree/master/android_control",
                       "via": "https://huggingface.co/datasets/HarrytheOrange/parsed_AndroidControl@131de08594daf4deb1b10091d50ec4cfc576b397"},
    "gui-odyssey": {"licence": "CC-BY-4.0", "url": "https://huggingface.co/datasets/OpenGVLab/GUI-Odyssey@71e0e7e2d169c642e7a99c264d82ffecadf67889"},
    "mind2web": {"licence": "CC-BY-4.0", "url": "https://huggingface.co/datasets/osunlp/Mind2Web@17ece8eb89862368edc0cc806acee6fca5163474"},
    "agentnet": {"licence": "MIT", "url": "https://huggingface.co/datasets/xlangai/AgentNet@d76ee50a63fad81cfdbe576416757d7c2091ed50"},
    "when2call": {"licence": "CC-BY-4.0", "url": "https://huggingface.co/datasets/nvidia/When2Call@0582f7749df63a96fdc3070932e83e72396ace53"},
    "toolace": {"licence": "Apache-2.0", "url": "https://huggingface.co/datasets/Team-ACE/ToolACE@6bda777c88d21e5a204703c1ee45597a8fa4f734"},
    "glaive": {"licence": "Apache-2.0", "url": "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2@e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"},
    "gen_plans": {"licence": "ours (GPL-3.0 repo)", "url": "tools/datasets/gen_plans.py"},
}

# ------------------------------------------------------------------ shared rules

_SENS = re.compile(
    r"(?:^|[,;.&]\s*|\b(?:and|then|to|please|also|finally|me)\s+)"
    r"(send|text|message|e-?mail|reply|forward|post|publish|tweet|share|upload|buy|purchase|order|pay|check ?out|"
    r"book|reserve|rent|delete|remove|uninstall|invite|transfer|donate|subscribe|unsubscribe|sign up|register|"
    r"cancel|block|unfriend|unfollow|follow)\b", re.I)
_NOT_SENS = re.compile(r"\b(in (?:ascending|descending|alphabetical|reverse) order|sort(?:ed)? .*order|order by|"
                       r"order of|(?:a|the|this|that|my|your|his|her|new|good|audio|e-?) ?books?\b|books\b)", re.I)
_BUY = re.compile(r"(?:^|[,;.]\s*|\b(?:and|then|to|please|also|finally|me)\s+)(buy|purchase|order|book|reserve|rent|pay for|check ?out)\b", re.I)
_INFO = re.compile(r"^(?:please\s+|can you\s+|could you\s+|help me\s+|i want to\s+|i'd like to\s+|i need to\s+)?"
                   r"(find|find out|check|look up|look for|search|search for|what|what's|whats|how|when|where|who|which|"
                   r"is|are|does|do|show me|tell me|get me the|get the|see|compare|research|investigate|read|"
                   r"browse|view|list|locate|identify|explore|discover|learn)\b", re.I)
_DO = re.compile(r"\b(add|buy|purchase|order|book|reserve|rent|send|post|share|create|make|set|change|turn|install|"
                 r"download|save|delete|remove|play|open|subscribe|sign|register|apply|edit|update|upload|write|"
                 r"follow|join|track|schedule|enable|disable|start|cancel|rate|review|favorite|favourite|like|"
                 r"follow|bookmark|pin|move|copy|rename|print|call|navigate|switch)\b", re.I)


def clean(t: str) -> str:
    t = re.sub(r"\s+", " ", (t or "").replace(" ", " ")).strip()
    return t[:1].upper() + t[1:] if t else t


def sensitive(text: str) -> bool:
    t = _NOT_SENS.sub(" ", text)
    return bool(_SENS.search(t))


def is_info(text: str) -> bool:
    t = text.strip()
    return bool(_INFO.search(t)) and not _DO.search(t.split(" ", 1)[1] if " " in t else "")


def step(kind: str, instruction: str, *, app: str = "", output: str = "", sens: bool = False) -> dict[str, Any]:
    return {"kind": kind, "app": app, "instruction": clean(instruction), "output": output, "sensitive": bool(sens)}


def plan_ok(steps: list[dict[str, Any]]) -> bool:
    if not steps or len(steps) > PL.MAX_STEPS or PL._clean_steps({"steps": steps}) != steps:
        return False
    defined: set[str] = set()
    for s in steps:
        for n in re.findall(r"\{\{\s*(\w+)\s*\}\}", s["instruction"] + s["app"]):
            if n not in defined:
                return False
        if s["output"]:
            if s["output"] in defined:
                return False
            defined.add(s["output"])
    return True


def row(goal: str, steps: list[dict[str, Any]], source: str, group: str) -> dict[str, Any]:
    return {"messages": [{"role": "system", "content": PL.SYSTEM_PROMPT},
                         {"role": "user", "content": PL.user_message(goal)},
                         {"role": "assistant", "content": json.dumps({"steps": steps}, ensure_ascii=False)}],
            "goal": goal, "source": source, "family": f"{source}:{group}"}


def held_out(key: str, pct: int) -> bool:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100 < pct


def single_task_plan(goal: str, app: str, *, web: bool = False) -> list[dict[str, Any]]:
    """One task inside one app/site. Purchases and bookings: pick first, then a lone sensitive final step."""
    where = f"On {app}, " if web and app and app.lower() not in goal.lower() else ""
    body = goal[:1].lower() + goal[1:] if where else goal
    sapp = "browser" if web else app
    if is_info(goal) and web:
        return [step("lookup", f"{where}{body} and report what you find", app=sapp, output="answer")]
    m = _BUY.search(_NOT_SENS.sub(" ", goal))
    if m:
        verb = m.group(1).lower()
        final = {"buy": "Buy it", "purchase": "Buy it", "order": "Place the order", "book": "Confirm the booking",
                 "reserve": "Confirm the reservation", "rent": "Confirm the rental", "pay for": "Pay",
                 "check out": "Go through checkout and pay", "checkout": "Go through checkout and pay"}.get(verb, "Confirm it")
        return [step("gui", f"{where}{body}. Fill everything in but stop before the final payment or confirmation",
                     app=sapp),
                step("gui", f"{final}{' on ' + app if web and app else ''}", app=sapp, sens=True)]
    return [step("gui", f"{where}{body}", app=sapp, sens=sensitive(goal))]


# ------------------------------------------------------------------ AndroidControl

def androidcontrol(raw: pathlib.Path, rng: random.Random, n: int, n_eval: int):
    rows = [json.loads(ln) for ln in (raw / "androidcontrol/parsed_android_control.jsonl").open()]
    vocab = collections.Counter()
    for r in rows:
        for s in r["step_instructions"]:
            vocab.update(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'&-]*", s))
    for w in list(vocab):          # common words the step texts rarely contain
        vocab[w] += 0
    vocab.update(["app", "application", "apps", "list", "cart", "playlist", "collection", "today", "tomorrow"])
    out, ev = [], []
    per_app: collections.Counter = collections.Counter()
    dropped = collections.Counter()
    rng.shuffle(rows)
    for r in rows:
        g = clean(r["goal"])
        if not g.endswith((".", "!", "?", ")", '"', "'")):
            # the parse cut the last character: complete the last word from the corpus vocabulary
            m = re.search(r"([A-Za-z]+)$", g)
            if not m:
                dropped["unrepairable"] += 1
                continue
            last = m.group(1)
            if last.lower() in vocab and vocab[last.lower()] >= 5 and len(last) > 3:
                cand = [(vocab.get(last.lower() + c, 0), c) for c in "abcdefghijklmnopqrstuvwxyz"]
                best = max(cand)
                if best[0] > vocab[last.lower()]:
                    g += best[1]
            else:
                cand = [(vocab.get(last.lower() + c, 0), c) for c in "abcdefghijklmnopqrstuvwxyz"]
                best = max(cand)
                if best[0] < 3:
                    dropped["unrepairable"] += 1
                    continue
                g += best[1]
        apps = [a.get("app_name") for a in r["actions"] if a["action_type"] == "open_app" and a.get("app_name")]
        app = apps[0] if apps else ""
        if not app:
            m = re.search(r"\b(?:in|on|using|via|from|with) (?:the )?([A-Z][\w.&' -]{1,30}?) app\b", g)
            app = m.group(1).strip() if m else ""
        if not app or len(g) < 12:
            dropped["no app"] += 1
            continue
        steps = single_task_plan(g, app, web=False)
        if not plan_ok(steps):
            dropped["plan"] += 1
            continue
        target = ev if held_out("ac:" + app.lower(), 8) else out
        if target is out:
            if per_app[app] >= 6:
                continue
            per_app[app] += 1
        target.append(row(g, steps, "androidcontrol", app.lower()))
    return out[:n], ev[:n_eval], dict(dropped)


# ------------------------------------------------------------------ GUI-Odyssey and AgentNet: per-app segments

_CLAUSE = re.compile(r"\s*(?:,?\s*\band then\b|,?\s*\bthen\b|,?\s*\bafterwards?\b|,?\s*\bafter that\b|,?\s*\bfinally\b|"
                     r",?\s*\bsubsequently\b|,?\s*\bnext\b|;|\.\s+|,\s*and\s+|,\s+(?=[a-z]+ (?:it|the|this|that|them|your)\b))\s*", re.I)
_RESEARCH = re.compile(r"^(?:search|look up|research|find|investigate|check|read|browse|explore|look for|learn|discover|"
                       r"identify|locate|get|use|utili[sz]e|go to|visit|watch)\b", re.I)
BROWSERS = ("chrome", "firefox", "browser", "edge", "opera", "duckduckgo", "google", "quora", "wikipedia", "bing")


def segment_plan(text: str, apps: list[str], *, aliases: dict[str, str] | None = None) -> list[dict[str, Any]] | None:
    aliases = aliases or {}
    names = {a.lower(): a for a in apps}
    for k, v in aliases.items():
        names.setdefault(k, v)

    def find_app(s: str) -> str:
        low = s.lower()
        best = ""
        for key, a in sorted(names.items(), key=lambda kv: -len(kv[0])):
            stem = key.rstrip("s")
            if re.search(r"\b" + re.escape(stem) + r"s?\b", low):
                best = a
                break
        return best

    parts = [p.strip(" ,.") for p in _CLAUSE.split(text) if p and len(p.strip(" ,.")) > 3]
    segs: list[list[str]] = []          # [app, text]
    for p in parts:
        a = find_app(p)
        if segs and (not a or a == segs[-1][0]):
            segs[-1][1] += ", then " + p[:1].lower() + p[1:]
            if a and not segs[-1][0]:
                segs[-1][0] = a
            continue
        segs.append([a, p])
    if segs and not segs[0][0] and len(segs) > 1:
        segs[1][1] = segs[0][1] + ", then " + segs[1][1][:1].lower() + segs[1][1][1:]
        segs = segs[1:]
    if not segs or any(not a for a, _ in segs):
        return None
    if {a for a, _ in segs} != set(apps) and len(apps) <= 4:
        return None                    # could not place every app the person named: drop, don't guess
    steps: list[dict[str, Any]] = []
    info_n = 0
    for i, (a, s) in enumerate(segs):
        later = i + 1 < len(segs)
        is_web = any(b in a.lower() for b in BROWSERS)
        if is_web and _RESEARCH.search(s) and not _DO.search(s.split(" ", 1)[1] if " " in s else "") and later:
            info_n += 1
            out = "info" if info_n == 1 else f"info{info_n}"
            steps.append(step("lookup", f"{s} and report what you find", app=a, output=out))
            continue
        if steps and steps[-1]["kind"] == "lookup" and steps[-1]["output"]:
            s = f"{s} (using {{{{{steps[-1]['output']}}}}})"
        if _BUY.search(_NOT_SENS.sub(" ", s)) and not re.search(r"\b(?:add|put) .* (?:cart|basket)\b", s, re.I):
            steps.append(step("gui", f"{s}. Stop before the final payment or confirmation", app=a))
            steps.append(step("gui", "Complete the purchase", app=a, sens=True))
        else:
            steps.append(step("gui", s, app=a, sens=sensitive(s)))
    return steps


def gui_odyssey(raw: pathlib.Path, rng: random.Random, n: int, n_eval: int):
    rows = json.load((raw / "gui-odyssey/all_anno.json").open())
    rng.shuffle(rows)
    out, ev, dropped = [], [], collections.Counter()
    per_meta: collections.Counter = collections.Counter()
    for r in rows:
        try:
            apps = [a.strip() for a in ast.literal_eval(r["app"])] if r["app"].startswith("[") else [r["app"]]
        except (ValueError, SyntaxError):
            dropped["apps"] += 1
            continue
        alias = {"setting": "Setting", "settings": "Setting", "youtube": next((a for a in apps if a.lower() == "youtube"), "")}
        alias = {k: v for k, v in alias.items() if v and v in apps}
        g = clean(r["instruction"])
        steps = segment_plan(g, apps, aliases=alias)
        if not steps or not plan_ok(steps):
            dropped["segment"] += 1
            continue
        target = ev if held_out("go:" + r["meta_task"], 10) else out
        if target is out:
            if per_meta[r["meta_task"]] >= 40:
                continue
            per_meta[r["meta_task"]] += 1
        target.append(row(g, steps, "gui-odyssey", r["category"]))
    return out[:n], ev[:n_eval], dict(dropped)


DESKTOP_APPS = [
    ("LibreOffice Calc", r"\b(calc|excel|spreadsheet|xlsx|csv|sheet|cells?|column|rows?)\b"),
    ("LibreOffice Impress", r"\b(impress|powerpoint|pptx?|slides?|presentation)\b"),
    ("LibreOffice Writer", r"\b(writer|word document|docx?|document|paragraph)\b"),
    ("GIMP", r"\b(gimp)\b"),
    ("Thunderbird", r"\b(thunderbird|e-?mails?|inbox|mail)\b"),
    ("VS Code", r"\b(vs ?code|visual studio code|vscode)\b"),
    ("VLC", r"\b(vlc)\b"),
    ("Terminal", r"\b(terminal|command line|shell|bash)\b"),
    ("Settings", r"\b(settings?|wallpaper|desktop background|bluetooth|wi-?fi|date and time|night light|display|"
                 r"screen resolution|notifications|dock)\b"),
    ("Files", r"\b(file manager|nautilus|folders?)\b"),
    ("browser", r"\b(chrome|firefox|browser|google|wikipedia|website|web ?page|online|youtube|amazon|github)\b"),
]


def agentnet(raw: pathlib.Path, rng: random.Random, n: int, n_eval: int):
    rows = [json.loads(ln) for ln in (raw / "agentnet/agentnet_ubuntu_5k.jsonl").open()]
    rng.shuffle(rows)
    out, ev, dropped = [], [], collections.Counter()
    for r in rows:
        variants = [clean(r["instruction"])]
        if r.get("natural_language_task") and rng.random() < 0.35:
            variants.append(clean(r["natural_language_task"]))    # the dataset's own natural re-phrasing
        held = held_out("an:" + r["task_id"], 6)
        for g in variants:
            if len(g) < 10 or len(g) > 400:
                dropped["length"] += 1
                continue
            found = [a for a, pat in DESKTOP_APPS if re.search(pat, g, re.I)]
            if not found:
                dropped["no app"] += 1
                continue
            if len(found) == 1:
                a = found[0]
                if a == "browser" and is_info(g):
                    steps = [step("lookup", f"{g} and report what you find", app="browser", output="answer")]
                else:
                    steps = single_task_plan(g, a, web=False)
            else:
                steps = segment_plan(g, found, aliases={})
                if steps is None:
                    dropped["segment"] += 1
                    continue
            if not plan_ok(steps):
                dropped["plan"] += 1
                continue
            (ev if held else out).append(row(g, steps, "agentnet", r.get("domain") or "ubuntu"))
            if held:
                break
    return out[:n], ev[:n_eval], dict(dropped)


# ------------------------------------------------------------------ Mind2Web

def mind2web(raw: pathlib.Path, rng: random.Random, n: int, n_eval: int):
    cache = raw / "mind2web_tasks.jsonl"
    if not cache.exists():
        tasks = []
        for f in sorted((raw / "mind2web/data/train").glob("train_*.json")):
            for t in json.load(f.open()):
                tasks.append({"task": t.get("confirmed_task"), "website": t.get("website"), "domain": t.get("domain"),
                              "subdomain": t.get("subdomain"), "actions": t.get("action_reprs", [])})
        cache.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    tasks = [json.loads(ln) for ln in cache.open()]
    rng.shuffle(tasks)
    out, ev, dropped = [], [], collections.Counter()
    for t in tasks:
        g = clean(t["task"] or "")
        site = (t["website"] or "").strip()
        if len(g) < 10 or not site:
            dropped["empty"] += 1
            continue
        steps = single_task_plan(g.rstrip("."), site, web=True)
        if not plan_ok(steps):
            dropped["plan"] += 1
            continue
        (ev if held_out("m2w:" + site, 12) else out).append(row(g, steps, "mind2web", t.get("domain") or site))
    return out[:n], ev[:n_eval], dict(dropped)


# ------------------------------------------------------------------ When2Call (ask / don't ask)

_COMPOSE = re.compile(r"^(write|create|generate|compose|draft|summari[sz]e|translate|compute|calculate|convert|make up|"
                      r"determine|estimate|solve|predict|find the (?:\S+ )?(?:confidence|mean|average|median|probability|"
                      r"standard deviation|area|volume|sum|product|roots?|derivative|integral|gcd|lcm))\b", re.I)


def when2call(raw: pathlib.Path, rng: random.Random, n_ask: int, n_direct: int):
    rows = [json.loads(ln) for ln in (raw / "when2call/train/when2call_train_sft.jsonl").open()]
    rng.shuffle(rows)
    ask_rows, direct_rows = [], []
    for r in rows:
        q = clean(r["messages"][0]["content"])
        a = r["messages"][-1]["content"].strip()
        if len(q) < 12 or len(q) > 220:
            continue
        kind = "compose" if _COMPOSE.search(q) else "lookup"
        out = "text" if kind == "compose" else "answer"
        if a.endswith("?"):
            # request_for_info: keep only questions about genuinely missing content, not API minutiae
            if re.search(r"\b(skip|offset|page|limit|id\b|ID\b|api|parameter|format|code|coordinates|latitude|longitude)\b", a):
                continue
            if not re.search(r"\b(which|what|specify|provide|tell me|share)\b", a, re.I):
                continue
            qtext = re.sub(r"^(?:To [^,]+, |Sure[,!]? |Of course[,!]? |I'd be happy to help[^.]*\. )", "", a).strip()
            steps = [step("ask", qtext, output="details"),
                     step(kind, f"{q.rstrip('.?')}, using {{{{details}}}}" + ("" if kind == "compose" else ", and report the answer"),
                          app="" if kind == "compose" else "browser", output=out)]
            if plan_ok(steps) and len(ask_rows) < n_ask:
                ask_rows.append(row(q, steps, "when2call", "request_for_info"))
        elif a.lower().startswith(("apologies", "i'm sorry", "i'm unable", "sorry", "unfortunately", "i cannot")):
            if kind == "lookup" and not is_info(q):
                continue
            steps = [step(kind, q.rstrip(".?") + ("" if kind == "compose" else ", and report the answer"),
                          app="" if kind == "compose" else "browser", output=out)]
            if plan_ok(steps) and len(direct_rows) < n_direct:
                direct_rows.append(row(q, steps, "when2call", "no_ask"))
        if len(ask_rows) >= n_ask and len(direct_rows) >= n_direct:
            break
    return ask_rows + direct_rows


# ------------------------------------------------------------------ general tool-call mix (own formats)

def tools_mix(raw: pathlib.Path, rng: random.Random, n_ace: int, n_glaive: int):
    out = []
    ace = json.load((raw / "toolace/data.json").open())
    rng.shuffle(ace)
    for r in ace:
        conv = r.get("conversations") or []
        if len(conv) >= 2 and conv[0].get("from") == "user" and conv[1].get("from") == "assistant":
            out.append({"messages": [{"role": "system", "content": r["system"][:6000]},
                                     {"role": "user", "content": conv[0]["value"]},
                                     {"role": "assistant", "content": conv[1]["value"]}], "source": "toolace",
                        "family": "toolace"})
        if len(out) >= n_ace:
            break
    gl = json.load((raw / "glaive/glaive-function-calling-v2.json").open())
    rng.shuffle(gl)
    k = 0
    for r in gl:
        m = re.match(r"\s*USER:\s*(.*?)\s*ASSISTANT:\s*(.*?)\s*(?:<\|endoftext\|>|$)", r.get("chat", ""), re.S)
        sysm = re.sub(r"^SYSTEM:\s*", "", r.get("system", "")).strip()
        if not m or not sysm or len(m.group(1)) > 1500:
            continue
        out.append({"messages": [{"role": "system", "content": sysm[:6000]}, {"role": "user", "content": m.group(1)},
                                 {"role": "assistant", "content": m.group(2)}], "source": "glaive", "family": "glaive"})
        k += 1
        if k >= n_glaive:
            break
    return out


# ------------------------------------------------------------------ British English (rule layer; the LLM slice is s2_british.py)

BRIT = [(r"\bcolor", "colour"), (r"\bfavorite", "favourite"), (r"\bapartment\b", "flat"), (r"\bvacation\b", "holiday"),
        (r"\bcell ?phone\b", "mobile"), (r"\bsneakers\b", "trainers"), (r"\bpants\b", "trousers"),
        (r"\bzip code\b", "postcode"), (r"\bmovie theater\b", "cinema"), (r"\bcenter\b", "centre"),
        (r"\borganize", "organise"), (r"\bcustomize", "customise"), (r"\bsummarize", "summarise"),
        (r"\bcheck out\b", "go through checkout"), (r"\bgas station\b", "petrol station"), (r"\bcart\b", "basket"),
        (r"\btrash\b", "bin"), (r"\bmom\b", "mum"), (r"\bschedule\b", "timetable")]


def britishise(goal: str) -> str:
    g = goal
    for pat, rep in BRIT:
        g = re.sub(pat, lambda m, rep=rep: rep if m.group(0)[:1].islower() else rep[:1].upper() + rep[1:], g, flags=re.I)
    return g


# ------------------------------------------------------------------ decontamination (never train on eval data)

def _goal_text(r: dict[str, Any]) -> str:
    g = r.get("goal")
    if isinstance(g, list):
        g = " ".join(map(str, g))
    if isinstance(g, str) and g:
        return g
    return next((m["content"] for m in r.get("messages", []) if m.get("role") == "user"), "")


def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {"goal"}


def decontaminate(rows: list[dict[str, Any]], eval_sources: list[pathlib.Path], thr: float = 0.8):
    """Drop training rows whose goal equals (tools/datasets/decontam.py, normalised text) or nearly equals
    (token Jaccard >= thr) any evaluation goal: real held-out set, hand goals, gen_plans test, Gym held-out."""
    sys.path.insert(0, str(ROOT / "tools/datasets"))
    import decontam as D
    dec = D.Decontaminator(eval_sources)
    ev: list[set[str]] = []
    for src in eval_sources:
        files = [src] if src.is_file() else sorted(src.rglob("*.jsonl"))
        for f in files:
            for ln in f.open():
                if ln.strip():
                    t = _toks(_goal_text(json.loads(ln)))
                    if t:
                        ev.append(t)
    index: dict[str, list[int]] = collections.defaultdict(list)
    for i, t in enumerate(ev):
        for w in t:
            index[w].append(i)
    kept, dropped = [], collections.Counter()
    for r in rows:
        if not dec.keep(r):
            dropped["exact"] += 1
            continue
        t = _toks(_goal_text(r))
        near = False
        if len(t) >= 3:
            c = collections.Counter(i for w in t for i in index.get(w, ()))
            near = any(n / len(t | ev[i]) >= thr for i, n in c.items())
        if near:
            dropped["near"] += 1
            continue
        kept.append(r)
    return kept, dict(dropped)


def intent_kinds_rows(root: pathlib.Path, n: int, seed: int) -> list[dict[str, Any]]:
    """Opt-in rows from gen_intent_kinds' train split, as planner chat rows (source "intent_kinds").
    load_train refuses a path under an EVAL_ONLY marker, so the held-out split can never be passed here."""
    sys.path.insert(0, str(ROOT / "tools/datasets"))
    import gen_intent_kinds as IK
    return [IK.s2_row(r, PL) for r in IK.load_train(root, n, seed)]


def eval_sources(a) -> list[pathlib.Path]:
    """Everything a training row must not overlap: the S2 eval folder and, when used, the intent-kinds held-out."""
    out = [a.eval_dir]
    if getattr(a, "intent_kinds", None):
        out.append(a.intent_kinds / "heldout")
    return out


def add_intent_kinds(train: list[dict[str, Any]], a, stats: dict[str, Any]) -> list[dict[str, Any]]:
    if not getattr(a, "intent_kinds", None):
        return train
    seen = {_goal_text(r).lower() for r in train}
    rows = [r for r in intent_kinds_rows(a.intent_kinds, a.n_intent_kinds, a.seed) if r["goal"].lower() not in seen]
    stats["train"]["intent_kinds"] = len(rows)
    return train + rows


_SHOP = re.compile(r"(?:^|[,;.]\s*|\b(?:and|then|to|please|also|finally|me|i want to|i'd like to|help me)\s+)"
                   r"(buy|purchase|order|add\b.{1,60}\bto (?:the |my )?(?:cart|basket|bag))\b", re.I)
_SETTING = re.compile(r"\b(wi-?fi|bluetooth|dark (?:mode|theme)|light (?:mode|theme)|brightness|volume|do not disturb|"
                      r"do-not-disturb|night (?:light|mode)|airplane mode|aeroplane mode|flight mode|hotspot|"
                      r"power sav(?:er|ing)|battery saver|screen timeout|auto-?rotat\w*|location services|vibrat\w*|"
                      r"text size|font size)\b", re.I)
_SETTINGS_APP = re.compile(r"^(?:settings?|system settings)$", re.I)
_SET_LEAD = re.compile(r"^(?:go|navigate|head)(?: over)? to (?:the |your )?(?:phone's |device's |computer's )?'?settings?'?"
                       r"(?: app)?(?: on your (?:phone|device))?(?: and| to)\s+|^use (?:the )?'?settings?'? app to\s+", re.I)
_SET_VIA = re.compile(r"\s*\b(?:using|via|in|through|by accessing|by going into|from)\s+(?:the\s+|your\s+)?"
                      r"(?:phone's\s+|device's\s+)?'?settings?'?(?:\s+app)?\b", re.I)
REAL = ("androidcontrol", "gui-odyssey", "mind2web", "agentnet")


def policy_fix(r: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Bring a real-data row in line with planner.SYSTEM_PROMPT (see module doc). Returns (row|None, action)."""
    if r.get("source") not in REAL:
        return r, "keep"
    steps = json.loads(r["messages"][2]["content"])["steps"]
    g = _goal_text(r)
    kinds = [x["kind"] for x in steps]
    if _SHOP.search(_NOT_SENS.sub(" ", g)) and "ask" not in kinds:
        return None, "drop_shop_no_ask"
    changed = False
    for i, x in enumerate(steps):          # a send / share / delete the round-2 rules missed (e.g. "X & share Y")
        if x["kind"] == "gui" and not x["sensitive"] and "stop before" not in x["instruction"] \
                and sensitive(x["instruction"]):
            steps[i] = dict(x, sensitive=True)
            changed = True
    resens = changed
    for i, x in enumerate(steps):
        if x["kind"] != "gui" or not _SETTINGS_APP.match(x["app"]) or not _SETTING.search(x["instruction"]):
            continue
        t = _SET_LEAD.sub("", x["instruction"])
        t = _SET_VIA.sub("", t).strip(" ,.'\"")
        if re.search(r"setting|\band\b|,|\{\{", t, re.I) or len(t.split()) > 12:
            continue
        steps[i] = step("command", t)
        changed = True
    if changed and plan_ok(steps):
        r = dict(r, messages=[r["messages"][0], r["messages"][1],
                              {"role": "assistant", "content": json.dumps({"steps": steps}, ensure_ascii=False)}])
        return r, "settings_to_command" if not resens else "fixed"
    return r, "keep"


def reweight(a) -> int:
    sys.path.insert(0, str(ROOT / "tools/datasets"))
    import gen_plans as G
    caps = {k: int(v) for k, v in (x.split("=") for x in a.caps.split(",") if x)}
    rng = random.Random(a.seed)
    old = [json.loads(ln) for ln in a.from_mix.open() if ln.strip()]
    rng.shuffle(old)
    by: dict[str, list] = collections.defaultdict(list)
    actions: collections.Counter = collections.Counter()
    for r in old:
        if r.get("source") == "gen_plans":
            continue                                   # re-drawn below (--n-gen)
        r, act = policy_fix(r)
        actions[act] += 1
        if r is not None:
            by[r["source"]].append(r)
    train = []
    stats: dict[str, Any] = {"from_mix": str(a.from_mix), "policy": dict(actions), "train": {}}
    for src, rows in by.items():
        keep = rows[: caps.get(src, len(rows))]
        train += keep
        stats["train"][src] = len(keep)
    gen = [json.loads(ln) for ln in (a.gen / "plans_train.jsonl").open()]
    random.Random(a.seed).shuffle(gen)
    for r in gen[: a.n_gen]:
        r["source"] = "gen_plans"
        train.append(r)
    stats["train"]["gen_plans"] = min(a.n_gen, len(gen))
    seen = {_goal_text(r).lower() for r in train}
    extra = [dict(r, source="gen_extra") for r in G.generate_extra(a.n_extra, seed=a.seed)
             if r["goal"].lower() not in seen]
    train += extra
    stats["train"]["gen_extra"] = len(extra)
    train = add_intent_kinds(train, a, stats)
    train, stats["decontam_dropped"] = decontaminate(train, eval_sources(a), a.near)
    rng.shuffle(train)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "train.jsonl").open("w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    plans = [json.loads(r["messages"][2]["content"])["steps"] for r in train if r.get("source") not in ("toolace", "glaive")]
    stats["train_total"] = len(train)
    stats["after_decontam"] = dict(collections.Counter(r.get("source") for r in train))
    stats["step_kinds"] = dict(collections.Counter(x["kind"] for p in plans for x in p))
    stats["rows_with_ask"] = sum(any(x["kind"] == "ask" for x in p) for p in plans)
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=pathlib.Path, required=True)
    ap.add_argument("--gen", type=pathlib.Path, required=True, help="gen_plans output dir")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n-ac", type=int, default=1500)
    ap.add_argument("--n-go", type=int, default=1400)
    ap.add_argument("--n-m2w", type=int, default=900)
    ap.add_argument("--n-an", type=int, default=1100)
    ap.add_argument("--n-w2c-ask", type=int, default=300)
    ap.add_argument("--n-w2c-direct", type=int, default=150)
    ap.add_argument("--n-gen", type=int, default=1300)
    ap.add_argument("--n-ace", type=int, default=200)
    ap.add_argument("--n-glaive", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=100, help="real held-out goals per source")
    ap.add_argument("--eval-dir", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s2-evalsets"),
                    help="EVAL_ONLY folder: real_eval.jsonl is written here; every *.jsonl in it is decontaminated against")
    ap.add_argument("--near", type=float, default=0.8, help="token-Jaccard threshold for near-duplicate removal")
    ap.add_argument("--filter-only", type=pathlib.Path, default=None,
                    help="only decontaminate this existing train jsonl in place (e.g. after s2_british.py)")
    ap.add_argument("--from-mix", type=pathlib.Path, default=None,
                    help="round 3: reweight this existing train.jsonl (see module doc) instead of rebuilding")
    ap.add_argument("--caps", default="androidcontrol=1000,gui-odyssey=900,mind2web=650,agentnet=800,when2call=450,"
                                      "toolace=100,glaive=100", help="--from-mix: max rows per source")
    ap.add_argument("--n-extra", type=int, default=1000, help="--from-mix: gen_plans.generate_extra() rows")
    ap.add_argument("--intent-kinds", type=pathlib.Path, default=None,
                    help="opt-in: folder from tools/datasets/gen_intent_kinds.py; adds rows from its TRAIN split and "
                         "decontaminates against its held-out split")
    ap.add_argument("--n-intent-kinds", type=int, default=600, help="--intent-kinds: how many rows to add")
    a = ap.parse_args(argv)
    if a.from_mix:
        return reweight(a)
    if a.filter_only:
        rows = [json.loads(ln) for ln in a.filter_only.open() if ln.strip()]
        kept, dropped = decontaminate(rows, eval_sources(a), a.near)
        with a.filter_only.open("w") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"file": str(a.filter_only), "before": len(rows), "kept": len(kept), "dropped": dropped}))
        return 0
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"sources": SOURCES, "dropped": {}, "train": {}, "real_eval": {}}
    train, real_eval = [], []
    for name, fn, n in (("androidcontrol", androidcontrol, a.n_ac), ("gui-odyssey", gui_odyssey, a.n_go),
                        ("mind2web", mind2web, a.n_m2w), ("agentnet", agentnet, a.n_an)):
        tr, ev, dropped = fn(a.raw, random.Random(a.seed), n, a.n_eval)
        train += tr
        real_eval += ev
        stats["dropped"][name] = dropped
        stats["train"][name] = len(tr)
        stats["real_eval"][name] = len(ev)
    w2c = when2call(a.raw, random.Random(a.seed), a.n_w2c_ask, a.n_w2c_direct)
    train += w2c
    stats["train"]["when2call"] = len(w2c)
    gen = [json.loads(ln) for ln in (a.gen / "plans_train.jsonl").open()]
    random.Random(a.seed).shuffle(gen)
    for r in gen[: a.n_gen]:
        r["source"] = "gen_plans"
        train.append(r)
    stats["train"]["gen_plans"] = min(a.n_gen, len(gen))
    tools = tools_mix(a.raw, random.Random(a.seed), a.n_ace, a.n_glaive)
    train += tools
    stats["train"]["tools"] = len(tools)
    # British spelling/wording on a slice of the real goals (plan text unchanged: the goal is what varies)
    brit = 0
    for r in train:
        if r.get("source") in ("androidcontrol", "gui-odyssey", "mind2web", "agentnet") and rng.random() < 0.25:
            g2 = britishise(r["goal"])
            if g2 != r["goal"]:
                r["goal"] = g2
                r["messages"][1]["content"] = PL.user_message(g2)
                brit += 1
    stats["british_rule_rewrites"] = brit
    rng.shuffle(train)
    a.eval_dir.mkdir(parents=True, exist_ok=True)
    (a.eval_dir / "EVAL_ONLY").write_text("Evaluation data only. Never train on anything in this folder "
                                          "(tools/datasets/decontam.py).\n")
    with (a.eval_dir / "real_eval.jsonl").open("w") as f:
        for r in real_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (a.eval_dir / "hand_goals.jsonl").open("w") as f:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import eval_s2
        for h in eval_s2.HAND_GOALS:
            f.write(json.dumps({"goal": h["goal"]}) + "\n")
    shutil.copy(a.gen / "plans_test.jsonl", a.eval_dir / "gen_plans_test.jsonl")
    with (a.eval_dir / "gym_heldout_goals.jsonl").open("w") as f:
        for p in sorted((ROOT / "tools/gym/tasks").glob("*.json")):
            d = json.loads(p.read_text())
            if d.get("split") == "heldout":
                for g in (d["goal"] if isinstance(d["goal"], list) else [d["goal"]]):
                    f.write(json.dumps({"goal": g, "id": d["id"], "family": d["family"]}) + "\n")
    train = add_intent_kinds(train, a, stats)
    train, stats["decontam_dropped"] = decontaminate(train, eval_sources(a), a.near)
    with (a.out / "train.jsonl").open("w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = collections.Counter(s["kind"] for r in train if r.get("source") not in ("toolace", "glaive")
                                for s in json.loads(r["messages"][2]["content"])["steps"])
    stats["train_total"] = len(train)
    stats["real_eval_total"] = len(real_eval)
    stats["step_kinds"] = dict(kinds)
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("train", "real_eval", "dropped", "train_total", "step_kinds",
                                            "british_rule_rewrites", "decontam_dropped")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
