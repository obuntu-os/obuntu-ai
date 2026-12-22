#!/usr/bin/env python3
"""prompt_opt: automated prompt optimisation for the Pilot's text-only actor (Actor-lite), before any fine-tuning.

The question: can a better system prompt (rules text) make Actor-lite pick the right KIND of first action
(set / open_app / in_app / open_url, see docs/models/intent-kinds.md) without making it worse at anything else?
The prompt is the OS's `ELEMENTS_SYSTEM` (computer/providers/jsonplan.py). Every candidate is that prompt plus
systematic edits, scored by the same code the intent-kinds eval uses (intent_kinds_eval.judge), with the same
runtime JSON schema, thinking off, temperature 0.

    # 1. (optional) let a larger local model propose rule blocks from the mistakes the current prompt makes
    python3 tools/bench/prompt_opt.py propose --data ~/obuntu-models/intent-kinds --work W --proposer-gguf Q.gguf
    # 2. search: score the candidates on the DEV sample of the TRAIN split, pick the best within the token budget
    python3 tools/bench/prompt_opt.py search  --data ~/obuntu-models/intent-kinds --work W --serve auto
    # 2b. round 2: best kind accuracy with set-capability and open_app-target no worse than now (DEV), same budget
    python3 tools/bench/prompt_opt.py constrained --data ~/obuntu-models/intent-kinds --work W2
    # 3. judge the winner ONCE on the full held-out split against the current prompt, per request, then the gate
    python3 tools/bench/prompt_opt.py final   --data ~/obuntu-models/intent-kinds --work W --serve auto
    # inspect without a model
    python3 tools/bench/prompt_opt.py candidates --data ~/obuntu-models/intent-kinds

What a candidate is (all edits are pure functions of the runtime prompt, so the list is deterministic):
  * rules text   a kind-decision block ("a setting -> set; only opening a settings page -> open_app settings; an
                 action inside a running app -> focus_window / key, never open_app"), in four wordings;
  * settings     the runtime's "NEVER by clicking through settings panels" sentence re-worded so that merely
                 opening a settings page is not a "setting change";
  * few-shot     a block of contrasting examples drawn ONLY from the TRAIN split ("open the bluetooth settings" vs
                 "turn bluetooth on", "open spotify" vs "skip this song", "open a new tab"), 4 / 8 / 12 requests,
                 contrast-picked or random (the control);
  * placement    where a block goes: after the identity, after the common rules, after the settings sentence, or
                 at the very end (after the settings catalog);
  * proposals    optional rule blocks written by a larger local model that was shown the current prompt and its
                 mistakes on TUNE rows (never on DEV rows, never on the held-out split).
Search is a small beam: every single edit, then combinations of the best of each kind, then the proposals.

Splits. The TRAIN split is cut by phrase template (the part of `template` after the last "|", hashed) into DEV
templates and POOL templates: the DEV sample (400 rows by default, seeded, category mix kept) uses only DEV
templates, the few-shot examples and the TUNE rows only POOL templates, so the examples a candidate shows are
never phrasings the DEV rows use. That is the same relation the held-out split has to the train split. The held-out
split is not opened by `search` or `propose`; `final` opens it once.

Selection. Score = kind accuracy on DEV. A candidate is eligible only if its prompt is within the token budget
(base + --extra-tokens, counted by the model's own tokenizer) and it does not lose more than --max-drop points of
set-capability accuracy or open_app-target accuracy against the current prompt on DEV. Ties go to the shorter
prompt. Tokens and milliseconds per request (cold prefill, and warm with the prompt cache the runtime uses) are
reported for every finalist: the model runs on CPU, so a longer prompt costs latency.

Final. `final` runs the winner and the current prompt on the full held-out split (once: a second run needs
--force), writes the per-request records and runs promotion_gate.py: target = kind accuracy, guards = set-capability
and open_app-target accuracy. It exits 0 only if the gate says promote.

Long runs: the llama-server is a memory-capped systemd user unit (MemoryMax, MemorySwapMax=0, --cache-ram 0), CPU
only, on its own port; a server that is already running is never touched. Run the driver itself the same way:
    systemd-run --user --unit=prompt-opt -p MemoryMax=8G -p MemorySwapMax=0 python3 tools/bench/prompt_opt.py search ...
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import pathlib
import random
import re
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools/datasets"), str(ROOT / "tools/bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gen_intent_kinds as G  # noqa: E402
import intent_kinds_eval as E  # noqa: E402

SEED = 7
DEV_ROWS = 400
TUNE_ROWS = 160
DEV_TEMPLATE_SHARE = 0.25            # of the train phrase templates, this share is used by DEV rows only
MAX_REPLY_TOKENS = 160                # a valid action is ~25 tokens; the cap only stops a runaway reply on a loaded CPU
SLOTS = ("after_head", "after_rules", "after_settings", "end")


# ------------------------------------------------------------------------------------------------ the prompt
class PromptShapeError(Exception):
    """The OS prompt no longer has the shape these edits know (the markers moved)."""


@dataclasses.dataclass(frozen=True)
class Parts:
    """The runtime prompt cut at the seams of jsonplan.py: identity + examples, the common rules, the sentence
    about the `set` action, the settings catalog. text() == the runtime prompt, byte for byte."""
    head: str
    rules: str
    settings: str
    catalog: str

    def text(self) -> str:
        return self.head + self.rules + self.settings + self.catalog


def split_prompt(system: str) -> Parts:
    a = system.find("Text inside <screen untrusted>")
    b = system.find("\nOS settings (")
    c = system.rfind("Settings: ")
    if not 0 < a < b < c:
        raise PromptShapeError("ELEMENTS_SYSTEM no longer has the head / common rules / set sentence / catalog "
                               "shape that prompt_opt.split_prompt cuts at; update the markers")
    parts = Parts(system[:a], system[a:b], system[b:c], system[c:])
    assert parts.text() == system
    return parts


@dataclasses.dataclass(frozen=True)
class Draft:
    """A candidate prompt in the making: the runtime parts, extra blocks per slot, and the edits applied."""
    parts: Parts
    blocks: tuple[tuple[str, str], ...] = ()          # (slot, text), in the order they were added
    edits: tuple[str, ...] = ()

    def render(self) -> str:
        p = self.parts
        at = lambda slot: "".join(b + "\n" for s, b in self.blocks if s == slot)  # noqa: E731
        return (p.head + at("after_head") + p.rules + ("\n" + at("after_rules").rstrip("\n") if at("after_rules") else "")
                + p.settings + at("after_settings") + p.catalog + ("\n" + at("end").rstrip("\n") if at("end") else ""))

    @property
    def name(self) -> str:
        return "+".join(self.edits) or "base"

    def with_block(self, slot: str, text: str, label: str) -> "Draft":
        return dataclasses.replace(self, blocks=self.blocks + ((slot, text.strip("\n")),), edits=self.edits + (label,))

    def with_settings(self, settings: str, label: str) -> "Draft":
        return dataclasses.replace(self, parts=dataclasses.replace(self.parts, settings=settings), edits=self.edits + (label,))


# The wording of the kind rules. {} = what the runtime's own text already says, kept as is.
KIND_RULES: dict[str, str] = {
    "list": (
        'Pick the action by what the user asks for:\n'
        '- change a setting ("turn bluetooth on", "volume to 40", "go dark"): set. Never open_app for a setting.\n'
        '- only open or look at a settings page ("open the bluetooth settings"): open_app with target "settings".\n'
        '- start an app that is not running ("open spotify"): open_app with the app name.\n'
        '- act inside an app that is running ("skip this song", "new tab", "mute the call"): focus_window with the '
        'app as target when it is not focused, otherwise key with its shortcut. Never open_app, even when the '
        'request starts with "open".\n'
        '- go to a website ("go to bbc.co.uk"): open_url.'),
    "never": (
        'open_app is ONLY for starting an app that is not running yet. It is never for a setting (use set), never '
        'for a settings page ("open the wifi settings" is open_app with target "settings"), and never for something '
        'done inside a running app ("skip this song", "open a new tab", "reply to that email"): for those use '
        'focus_window on the app, or key when it already has focus.'),
    "ifthen": (
        'Decide the kind of action first. If the request changes how the system behaves: set. If it asks to open '
        'or show a settings page without changing it: open_app, target "settings". If it names an app that is not '
        'in OPEN WINDOWS: open_app. If it is a step inside an app that is in OPEN WINDOWS: focus_window (or key if '
        'the app is ACTIVE WINDOW). If it names a website: open_url.'),
    "panel": (
        'Opening a settings page is open_app with target "settings", not set. Doing something inside a running '
        'app is focus_window or key, never open_app.'),
}
# the runtime's sentence about set, and two re-wordings (the second also says what is NOT a setting change)
_SET_NEVER = "NEVER by clicking through settings panels."
SETTINGS_EDITS: dict[str, tuple[str, str]] = {
    "panel": (_SET_NEVER, 'NEVER by clicking through settings panels. Only opening or showing a settings page is not '
                          'a change: that is open_app with target "settings".'),
    "soft": (_SET_NEVER, 'not by clicking through settings panels. If the user only asks to open or show a settings '
                         'page, use open_app with target "settings".'),
}


def apply_settings_edit(d: Draft, name: str) -> Draft | None:
    old, new = SETTINGS_EDITS[name]
    if old not in d.parts.settings:
        return None                                   # the OS prompt moved on: this edit does not apply
    return d.with_settings(d.parts.settings.replace(old, new, 1), f"S:{name}")


# ------------------------------------------------------------------------------------------------ splits
def row_core(row: dict[str, Any]) -> str:
    """The phrase a row says, without its framing: the last segment of its template ("skip this song")."""
    return row["template"].split("|")[-1].strip().lstrip("=")


def is_dev_template(row: dict[str, Any], share: float = DEV_TEMPLATE_SHARE) -> bool:
    h = int(hashlib.sha1(("devsplit|" + row_core(row)).encode()).hexdigest(), 16) % 10_000
    return h < share * 10_000


def split_train(rows: list[dict[str, Any]], *, dev_n: int = DEV_ROWS, tune_n: int = TUNE_ROWS, seed: int = SEED
                ) -> dict[str, list[dict[str, Any]]]:
    """TRAIN rows -> dev (selection), tune (error mining for the proposer) and pool (few-shot examples).
    dev draws only from DEV templates; tune and pool never contain a DEV template or a DEV text."""
    bad = [r for r in rows if r.get("split") != "train" or r.get("EVAL_ONLY") or not str(r.get("id", "")).startswith("ik-t-")]
    if bad:
        raise SystemExit(f"{len(bad)} rows are not train rows (first: {bad[0].get('id')}): prompt_opt only reads the train split")
    dev_pool = [r for r in rows if is_dev_template(r)]
    dev = E.pick(dev_pool, dev_n, seed)
    dev_texts = {E.norm(r["text"]) for r in dev}
    rest = [r for r in rows if not is_dev_template(r) and E.norm(r["text"]) not in dev_texts]
    tune = E.pick(rest, tune_n, seed + 1)
    tune_ids = {r["id"] for r in tune}
    return {"dev": dev, "tune": tune, "pool": [r for r in rest if r["id"] not in tune_ids]}


def check_separation(splits: dict[str, list[dict[str, Any]]], heldout: list[dict[str, Any]] | None = None) -> None:
    """Raise if DEV and the few-shot pool share a phrase, or if any train row sits in the held-out split."""
    dev, pool, tune = splits["dev"], splits["pool"], splits["tune"]
    dev_cores, dev_texts, dev_ids = {row_core(r) for r in dev}, {E.norm(r["text"]) for r in dev}, {r["id"] for r in dev}
    for name, rs in (("pool", pool), ("tune", tune)):
        if any(r["id"] in dev_ids or E.norm(r["text"]) in dev_texts or row_core(r) in dev_cores for r in rs):
            raise AssertionError(f"{name} shares a row, a text or a phrase template with DEV")
    if heldout is not None:
        held_ids = {r["id"] for r in heldout}
        held_texts = {E.norm(r["text"]) for r in heldout}
        for name, rs in splits.items():
            if any(r["id"] in held_ids or E.norm(r["text"]) in held_texts for r in rs):
                raise AssertionError(f"{name} contains a held-out key or text")


# ------------------------------------------------------------------------------------------------ few-shot
def example_line(row: dict[str, Any]) -> str:
    """'"skip this song" (spotify is open, not focused) -> {"action":"focus_window",...}': the request, the facts
    on the screen that decide the kind, and the answer the actor was trained to give."""
    scene, first = row["scene"], row["first"]
    wins = [w["class"] for w in scene["windows"]]
    note = ""
    if row["category"] == "in_app":
        app = row["app"]["class"]
        note = f" ({app} is focused)" if scene["active"] == app else f" ({app} is open, not focused)"
    elif row["category"] == "open_app" and first.get("target") not in wins and "settings" not in first["target"]:
        note = f" ({first['target']} is not running)"
    return f'"{row["text"].strip()}"{note} -> {G.actor_answer(first, row["say"])}'


def _clean(row: dict[str, Any]) -> bool:
    return not row["opener"] and not row["closer"] and not {"typo", "voice", "negation", "question"} & set(row["tags"])


def _pick_one(rows: list[dict[str, Any]], rng: random.Random, taken: set[str]) -> dict[str, Any] | None:
    """A short, clean-phrased row not used yet; falls back to any row."""
    for pool in ([r for r in rows if _clean(r)], rows):
        pool = [r for r in pool if r["id"] not in taken and row_core(r) not in taken]
        if pool:
            pool = sorted(pool, key=lambda r: (len(r["text"]), r["id"]))[:25]
            r = rng.choice(pool)
            taken.update((r["id"], row_core(r)))
            return r
    return None


def contrast_examples(pool: list[dict[str, Any]], n: int, seed: int = SEED, set_weight: bool = False) -> list[dict[str, Any]]:
    """n requests that contrast the kinds that get confused, in this order, drawn only from POOL rows:
      1  "open the <x> settings" (open_app) next to a `set` request about <x>
      2  an in-app request next to the open_app request for the same app ("skip this song" / "open spotify")
      3  an "open ..." request that is in-app ("open a new tab"), a negation, an open_url, a bare value
    set_weight: every other example is a `set` request, each for a different capability (round 2: the
    examples a model copies a capability id from).
    Deterministic for (pool, n, seed, set_weight)."""
    rng = random.Random(f"contrast|{seed}")
    taken: set[str] = set()
    by = lambda f: [r for r in pool if f(r)]  # noqa: E731
    panels = by(lambda r: r["category"] == "open_app" and "hard:settings_panel" in r["tags"] and "hard:negation" not in r["tags"])
    sets = by(lambda r: r["category"] == "set" and not any(t.startswith("hard:") for t in r["tags"]))
    app_open = by(lambda r: r["category"] == "open_app" and "hard:settings_panel" not in r["tags"])
    in_bg = by(lambda r: r["category"] == "in_app" and r["first"]["action"] == "focus_window" and "hard:open_verb" not in r["tags"])
    in_fg = by(lambda r: r["category"] == "in_app" and r["first"]["action"] == "key" and "hard:open_verb" not in r["tags"])
    in_open = by(lambda r: r["category"] == "in_app" and "hard:open_verb" in r["tags"])
    neg = by(lambda r: r["category"] == "set" and "hard:negation" in r["tags"])
    urls = by(lambda r: r["category"] == "open_url")
    out: list[dict[str, Any]] = []
    caps: set[str] = set()

    def add(r: dict[str, Any] | None) -> None:
        if r is not None:
            out.append(r)

    def panel_pair() -> None:
        p = _pick_one(panels, rng, taken)
        if p is None:
            return
        panel = (p["accept"][0] or "").split()[0] if p["accept"] else ""
        mates = [r for r in sets if panel and panel in r["text"].lower()] or sets
        add(p)
        mate = _pick_one(mates, rng, taken)
        add(mate)
        if mate is not None:
            caps.add(mate["first"]["capability"])

    def set_new() -> None:
        r = _pick_one([x for x in sets if x["first"]["capability"] not in caps], rng, taken)
        if r is not None:
            caps.add(r["first"]["capability"])
            add(r)

    def app_pair(background: bool) -> None:
        r = _pick_one(in_bg if background else in_fg, rng, taken)
        if r is None:
            return
        add(r)
        apps = {E.clean_target(a) for a in r["accept"]}
        add(_pick_one([o for o in app_open if apps & {E.clean_target(a) for a in o["accept"]}], rng, taken))

    steps: list[Callable[[], None]] = [panel_pair, lambda: app_pair(False), panel_pair, lambda: app_pair(True),
                                       lambda: add(_pick_one(in_open, rng, taken)), lambda: add(_pick_one(neg, rng, taken)),
                                       lambda: add(_pick_one(urls, rng, taken)), lambda: add(_pick_one(in_open, rng, taken)),
                                       lambda: app_pair(False), lambda: add(_pick_one(sets, rng, taken))]
    if set_weight:
        steps = [panel_pair, set_new, lambda: app_pair(False), set_new, lambda: add(_pick_one(in_open, rng, taken)), set_new,
                 panel_pair, lambda: app_pair(True), lambda: add(_pick_one(neg, rng, taken)), set_new,
                 lambda: add(_pick_one(urls, rng, taken))]
    for step in itertools.cycle(steps):
        if len(out) >= n or len(taken) > 6 * n + 40:
            break
        step()
    return out[:n]


def random_examples(pool: list[dict[str, Any]], n: int, seed: int = SEED) -> list[dict[str, Any]]:
    """The control: n pool rows with the category mix of the pool, no contrast."""
    rng = random.Random(f"random|{seed}")
    return E.pick(sorted(pool, key=lambda r: r["id"]), n, rng.randrange(10 ** 6))[:n]


def fewshot_block(rows: list[dict[str, Any]]) -> str:
    return ("Examples of picking the kind of action (the screen facts that decide it are in brackets):\n"
            + "\n".join("- " + example_line(r) for r in rows))


# ------------------------------------------------------------------------------------------------ candidates
@dataclasses.dataclass
class Candidate:
    name: str
    system: str
    edits: tuple[str, ...]
    examples: tuple[str, ...] = ()           # ids of the train rows shown, for the record
    note: str = ""

    @property
    def sha(self) -> str:
        return E.prompt_sha(self.system)


def make(draft: Draft, examples: tuple[str, ...] = (), note: str = "") -> Candidate:
    return Candidate(draft.name, draft.render(), draft.edits, examples, note)


def fewshot_variants(pool: list[dict[str, Any]], seed: int = SEED) -> dict[str, tuple[str, tuple[str, ...]]]:
    out = {}
    for strat, n, fn in (("contrast", 4, contrast_examples), ("contrast", 8, contrast_examples),
                         ("contrast", 12, contrast_examples), ("random", 8, random_examples)):
        rows = fn(pool, n, seed)
        out[f"F:{strat}{n}"] = (fewshot_block(rows), tuple(r["id"] for r in rows))
    return out


def single_edits(base: Draft, pool: list[dict[str, Any]], seed: int = SEED) -> list[Candidate]:
    """The first round: the current prompt, then every edit alone. Order is fixed."""
    out = [make(base)]
    for kname in KIND_RULES:
        out.append(make(base.with_block("end", KIND_RULES[kname], f"K:{kname}@end")))
    for sname in SETTINGS_EDITS:
        d = apply_settings_edit(base, sname)
        if d is not None:
            out.append(make(d))
    for fname, (block, ids) in fewshot_variants(pool, seed).items():
        out.append(make(base.with_block("end", block, f"{fname}@end"), ids))
    return out


def placements(base: Draft, kname: str) -> list[Candidate]:
    """The rules block of one wording at the other places it can go."""
    return [make(base.with_block(slot, KIND_RULES[kname], f"K:{kname}@{slot}")) for slot in ("after_head", "after_rules", "after_settings")]


def proposal_singles(base: Draft, proposals: list[str]) -> list[Candidate]:
    return [make(base.with_block("end", text, f"K:llm{j}@end"), (), "proposed by a local model") for j, text in enumerate(proposals)]


def combine(base: Draft, pool: list[dict[str, Any]], best_k: list[str], best_f: list[str], best_s: list[str],
            seed: int = SEED, llm_blocks: dict[str, str] | None = None) -> list[Candidate]:
    """The second round: the best rules wordings x the best few-shot blocks, and the best pair also with the best
    settings wording. best_* are the edit labels ("K:list@end", "F:contrast8@end", "S:panel") of the winners of round one."""
    shots = fewshot_variants(pool, seed)
    out: list[Candidate] = []
    for n, (k, f) in enumerate(itertools.product(best_k, best_f)):
        kname, kslot = re.fullmatch(r"K:(\w+)@(\w+)", k).groups()
        kblock = KIND_RULES.get(kname) or (llm_blocks or {})[kname]
        fname = f.removesuffix("@end")
        block, ids = shots[fname]
        for s in [None] + (best_s if n == 0 else []):          # the settings wording only next to the best pair
            d = base
            if s:
                d = apply_settings_edit(d, s.split(":")[1]) or d
            d = d.with_block(kslot, kblock, k)
            d = d.with_block("end", block, f)
            out.append(make(d, ids))
    return out


def with_proposals(base: Draft, proposals: dict[str, str], best_f: str | None, pool: list[dict[str, Any]], seed: int = SEED
                   ) -> list[Candidate]:
    """Proposed rule blocks ({"llm1": text}) next to the best few-shot block."""
    if not best_f:
        return []
    block, ids = fewshot_variants(pool, seed)[best_f.removesuffix("@end")]
    return [make(base.with_block("end", text, f"K:{name}@end").with_block("end", block, best_f), ids, "proposed by a local model")
            for name, text in proposals.items()]


# ------------------------------------------------------------------------------------------------ round 2
COPY_REMINDER = "For set, copy the capability id exactly from Settings: below."


def fewshot_variants_r2(pool: list[dict[str, Any]], seed: int = SEED) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Round-2 example blocks: the round-1 winner's 8 contrasts, 6 plain, and 4 / 6 with `set` contrasts weighted in."""
    out = {}
    for label, n, weighted in (("F:contrast8", 8, False), ("F:contrast6", 6, False), ("F:cset6", 6, True), ("F:cset4", 4, True)):
        rows = contrast_examples(pool, n, seed, set_weight=weighted)
        out[label] = (fewshot_block(rows), tuple(r["id"] for r in rows))
    return out


def constrained_candidates(base: Draft, pool: list[dict[str, Any]], seed: int = SEED) -> list[Candidate]:
    """Round 2 (docs/models/prompt-optimisation.md): the round-1 winner's pieces (the settings-page rule `K:panel`,
    the contrast examples) with the rule and the examples BEFORE the settings catalog, so the catalog is the last
    thing before the user turn; fewer examples with `set` contrasts weighted in; and a one-line reminder to copy the
    capability id from the catalog. The first candidate is the round-1 winner itself, as the reference."""
    rule, shots = KIND_RULES["panel"], fewshot_variants_r2(pool, seed)

    def build(parts: list[tuple[str, str]], reminder: bool = False) -> Candidate:
        d, ids = base, ()
        for label, slot in parts:
            if label == "K:panel":
                d = d.with_block(slot, rule, f"K:panel@{slot}")
            else:
                d = d.with_block(slot, shots[label][0], f"{label}@{slot}")
                ids = shots[label][1]
        if reminder:
            d = d.with_block("after_settings", COPY_REMINDER, "R:copy@after_settings")
        return make(d, ids)

    A, R, E_ = "after_settings", "after_rules", "end"
    plans: list[tuple[list[tuple[str, str]], bool]] = [
        ([("K:panel", E_), ("F:contrast8", E_)], False),              # round-1 winner
        ([("K:panel", A), ("F:contrast8", A)], False),
        ([("K:panel", R), ("F:contrast8", A)], False),
        ([("K:panel", A), ("F:contrast6", A)], False),
        ([("K:panel", A), ("F:cset6", A)], False),
        ([("K:panel", A), ("F:cset4", A)], False),
        ([("K:panel", R), ("F:cset6", A)], False),
        ([("F:cset6", A)], False),
        ([("K:panel", A)], True),
        ([("K:panel", A), ("F:cset6", A)], True),
        ([("K:panel", A), ("F:cset4", A)], True),
        ([("K:panel", R), ("F:cset6", A)], True),
        ([("K:panel", A), ("F:contrast8", A)], True),                 # over the round-1 budget by the reminder's tokens
    ]
    return [build(parts, rem) for parts, rem in plans]


def constrained_ranking(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Eligible (within budget, no drop at all on set capability or open_app target against the current prompt on
    DEV) first, then kind accuracy, then fewer tokens."""
    return sorted(results, key=lambda r: (bool(r["ineligible"]), -r["scores"]["kind"], r["tokens"], r["name"]))


# ------------------------------------------------------------------------------------------------ budget
def approx_tokens(text: str) -> int:
    """A stand-in tokenizer for tests and for `candidates` without a server: ~3.8 characters per token, which is
    what Qwen3's tokenizer gave on the runtime prompt (2,385 characters, 630 tokens by llama-server /tokenize)."""
    return max(1, round(len(text) / 3.8))


def budget(base_tokens: int, extra: int) -> int:
    return base_tokens + max(0, extra)


def within_budget(tokens: int, base_tokens: int, extra: int) -> bool:
    return tokens <= budget(base_tokens, extra)


# ------------------------------------------------------------------------------------------------ scoring
def pct(v: float | None) -> str:
    return "  -  " if v is None else f"{100 * v:5.1f}"


def suite_acc(items: list[dict[str, Any]]) -> float | None:
    return round(sum(r["hit"] for r in items) / len(items), 4) if items else None


def summarize_items(suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {k: suite_acc(v) for k, v in suites.items()} | {"n": len(suites["kind"])}


def eligible(res: dict[str, Any], base: dict[str, Any], tokens: int, base_tokens: int, extra: int, max_drop: float) -> list[str]:
    """Why a candidate may not win (empty list = it may)."""
    why = []
    if not within_budget(tokens, base_tokens, extra):
        why.append(f"{tokens} tokens > budget {budget(base_tokens, extra)}")
    for suite in ("set_capability", "open_app_target"):
        d = 100 * ((res.get(suite) or 0) - (base.get(suite) or 0))
        if d < -max_drop:
            why.append(f"{suite} {d:+.1f} pts")
    return why


def rank(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Eligible candidates first: kind accuracy on DEV, then fewer tokens, then name (stable)."""
    return sorted(results, key=lambda r: (bool(r["ineligible"]), -r["scores"]["kind"], r["tokens"], r["name"]))


def paired_vs_base(base_items: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    import compare_runs
    return compare_runs.paired(base_items, items)


# ------------------------------------------------------------------------------------------------ the model
class Serving:
    """`servers` llama-server units on 127.0.0.1:port.. for the lifetime of the block: CPU only, each a systemd
    user unit with a memory cap, on its own port.

    Why several one-thread servers rather than one server with 8 threads: on a busy machine a multi-thread
    llama.cpp stalls at every synchronisation point whenever one of its threads is descheduled (measured here:
    0.4-1.4 s per generated token with 8 threads at load 40-90 on 28 cores, 0.16 s with one thread). The same
    thread budget as independent servers does not wait on anything; PoolChat spreads the requests."""

    def __init__(self, gguf: str, port: int, *, threads: int, memory: str, parallel: int, servers: int = 1, engine: str = "",
                 ctx: int = 4096, endpoint: str = "", unit: str = ""):
        self.gguf, self.port, self.parallel, self.servers = gguf, port, parallel, 1 if endpoint else servers
        self.threads, self.memory, self.engine, self.ctx = threads, memory, engine, ctx
        self.unit = unit or "prompt-opt"
        self.endpoints: list[str] = [endpoint] if endpoint else []
        self.units: list[str] = []

    @property
    def endpoint(self) -> str:
        return self.endpoints[0]

    def __enter__(self) -> "Serving":
        if self.endpoints:
            return self
        gguf = (E._first(E.MODEL_PATHS["actor"], "actor GGUF") if self.gguf in ("", "auto")
                else pathlib.Path(self.gguf).expanduser())
        engine = pathlib.Path(self.engine).expanduser() if self.engine else E._first(E.ENGINE_DIRS, "llama-server folder")
        ports = [self.port + k for k in range(self.servers)]
        busy = [p for p in ports if E.port_in_use(p)]
        if busy:
            raise SystemExit(f"port(s) {busy} in use: pick another --port (a running server is never touched)")
        try:
            for k, port in enumerate(ports):
                unit = f"{self.unit}-{port}"
                cmd = E.server_command(gguf, port, unit=unit, engine=engine, memory=self.memory, threads=self.threads,
                                       parallel=self.parallel, ctx=self.ctx, gpu_layers=0)
                if k == 0:
                    print("starting:", " ".join(cmd), f"(x{self.servers})", file=sys.stderr, flush=True)
                subprocess.run(cmd, check=True)
                self.units.append(unit)
            for port in ports:
                if not E.wait_ready(port):
                    raise SystemExit(f"llama-server on {port} did not come up: journalctl --user -u {self.unit}-{port}")
        except BaseException:
            self.__exit__()
            raise
        self.endpoints = [f"http://127.0.0.1:{p}/v1" for p in ports]
        return self

    def __exit__(self, *exc: Any) -> None:
        peaks = []
        for unit in self.units:
            peaks.append(subprocess.run(["systemctl", "--user", "show", unit, "-p", "MemoryPeak", "--value"],
                                        capture_output=True, text=True).stdout.strip())
            subprocess.run(["systemctl", "--user", "stop", unit], check=False)
        if self.units:
            print(f"stopped {len(self.units)} server(s) (MemoryPeak bytes: {', '.join(peaks)})", file=sys.stderr, flush=True)
        self.units = []


class PoolChat(E.ChatModel):
    """ChatModel over several identical servers: every request goes to the next one in turn."""

    def __init__(self, endpoints: list[str], **kw: Any):
        self.bases = [e.rstrip("/").removesuffix("/v1") for e in endpoints]
        self._turn = itertools.count()
        super().__init__(endpoints[0], post=self._route, **kw)

    def _route(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        base = self.bases[next(self._turn) % len(self.bases)]
        return E.post_json(url.replace(self.bases[0], base, 1), body)


def term_to_exit() -> None:
    """systemd stops a unit with SIGTERM: turn it into an exit so the server unit is stopped too."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def runtime_prompt() -> str:
    jsonplan, _ = E._runtime_modules()
    return jsonplan.ELEMENTS_SYSTEM


def load_splits(data: pathlib.Path, dev_n: int, tune_n: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """The train split only (decontam-guarded loader), cut into dev / tune / pool."""
    rows = G.load_train(data)
    splits = split_train(rows, dev_n=dev_n, tune_n=tune_n, seed=seed)
    check_separation(splits)
    return splits


def new_chat(serving: Serving, pooled: bool = True) -> Any:
    """pooled: spread over every server; otherwise talk to the first one only (the latency probes)."""
    if pooled and len(serving.endpoints) > 1:
        return PoolChat(serving.endpoints, max_tokens=MAX_REPLY_TOKENS, schema_mode="runtime")
    return E.ChatModel(serving.endpoints[0], max_tokens=MAX_REPLY_TOKENS, schema_mode="runtime")


def score(chat: Any, system: str, rows: list[dict[str, Any]], workers: int) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], list[tuple[str, dict]]]:
    """Run one prompt over rows. -> (per-request records per suite, server timing summary, replies)."""
    chat.meta.clear()
    adapter = E.ActorAdapter(chat, system)
    raws, judged, _ = E.score_rows(adapter, rows, workers=workers, progress=False)
    return E.item_records(rows, judged), E.timing_summary(chat.meta), raws


def latency_probe(chat: Any, system: str, rows: list[dict[str, Any]], n: int = 12) -> dict[str, Any]:
    """Milliseconds per request, one request at a time (the whole CPU for each): `cold` = the prompt is processed
    in full every time; `warm` = the server's prompt cache has the system prompt, as in the runtime."""
    adapter = E.ActorAdapter(chat, system)
    out: dict[str, Any] = {}
    sample = random.Random(SEED).sample(rows, n) if len(rows) > n else rows
    for mode, cache in (("cold", False), ("warm", True)):
        chat.cache_prompt = cache
        chat.meta.clear()
        if cache:
            adapter.predict(sample[0])             # prime the cache, not timed
            chat.meta.clear()
        ms = []
        for r in sample:
            t = time.time()
            adapter.predict(r)
            ms.append(1000 * (time.time() - t))
        out[mode] = {"ms_p50": round(statistics.median(ms)), "ms_mean": round(statistics.fmean(ms)),
                     "ms_p95": round(sorted(ms)[int(0.95 * (len(ms) - 1))]), **E.timing_summary(chat.meta)}
    chat.cache_prompt = True
    return out


# ------------------------------------------------------------------------------------------------ propose
def confusions(rows: list[dict[str, Any]], raws: list[tuple[str, dict]], per_pair: int = 3, seed: int = SEED) -> list[dict[str, Any]]:
    """What the current prompt gets wrong on rows: (gold kind, answered kind, count, a few requests)."""
    judged = [E.judge(r, p) for r, (_, p) in zip(rows, raws)]
    groups: dict[tuple[str, str], list[str]] = {}
    for r, j in zip(rows, judged):
        if not j["kind"]:
            groups.setdefault((r["category"], j["pred_kind"]), []).append(r["text"])
    rng = random.Random(seed)
    out = []
    for (gold, got), texts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        out.append({"gold": gold, "answered": got, "count": len(texts), "examples": rng.sample(texts, min(per_pair, len(texts)))})
    return out


def proposer_prompt(base_rules: str, mistakes: list[dict[str, Any]]) -> str:
    lines = [f'- should be {m["gold"]}, answered {m["answered"]} ({m["count"]}x): ' + "; ".join(f'"{t}"' for t in m["examples"])
             for m in mistakes[:8]]
    return (
        "You write instructions for a very small language model that drives a Linux desktop. For each request it "
        "answers with ONE JSON action. The kinds of first action are:\n"
        "- set: change an OS setting (theme, volume, Wi-Fi, Bluetooth, brightness, do not disturb...)\n"
        '- open_app: start an application that is not running, or open a settings page (target "settings")\n'
        "- focus_window / key: do something INSIDE an app that is already running (skip a song, new tab, mute a call)\n"
        "- open_url: go to a website\n\n"
        f"Its current instructions say:\n{base_rules}\n\n"
        "These are its most common mistakes:\n" + "\n".join(lines) + "\n\n"
        "Write ONE new block of instructions (at most 90 words, as a short bullet list) that would make it choose "
        "the right kind. Say what each kind is for and what it is NOT for. Do not copy the example requests. "
        "Reply with the block only.")


def clean_proposal(text: str, max_chars: int = 900) -> str | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```\w*\n|\n```$", "", t).strip()
    return t if 40 <= len(t) <= max_chars else None


def cmd_propose(a: argparse.Namespace) -> int:
    work = pathlib.Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    splits = load_splits(a.data.expanduser(), a.dev_n, a.tune_n, a.seed)
    base = split_prompt(runtime_prompt())
    with Serving(a.actor_gguf, a.port, threads=a.threads, memory=a.memory, parallel=a.parallel, servers=a.servers,
                 engine=a.engine, endpoint=a.endpoint) as s:
        _, _, raws = score(new_chat(s), base.text(), splits["tune"], a.servers * a.parallel)
    mistakes = confusions(splits["tune"], raws, seed=a.seed)
    print("mistakes of the current prompt on TUNE rows:", json.dumps([{k: m[k] for k in ("gold", "answered", "count")} for m in mistakes]))
    proposals: list[dict[str, Any]] = []
    prompt = proposer_prompt(base.rules + base.settings.split("Example:")[0], mistakes)
    with Serving(a.proposer_gguf, a.port + 40, threads=a.threads * a.servers, memory=a.proposer_memory, parallel=1, engine=a.engine,
                 ctx=8192, unit="prompt-opt-proposer") as p:
        for j in range(a.proposals * 2):
            if len(proposals) >= a.proposals:
                break
            body = {"model": "default", "temperature": 0.8, "top_p": 0.95, "seed": a.seed * 100 + j, "max_tokens": 400,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": prompt}]}
            try:
                reply = E.post_json(p.endpoint.rstrip("/") + "/chat/completions", body, timeout=900)
                text = clean_proposal(reply["choices"][0]["message"]["content"])
            except Exception as e:  # noqa: BLE001
                print(f"proposal {j}: {e}", file=sys.stderr)
                continue
            if text and text not in [x["text"] for x in proposals]:
                proposals.append({"seed": a.seed * 100 + j, "text": text})
                print(f"proposal {len(proposals)}: {text[:120]!r}...", file=sys.stderr, flush=True)
    (work / "proposals.json").write_text(json.dumps({"proposer": pathlib.Path(a.proposer_gguf).name, "prompt": prompt,
                                                      "mistakes": mistakes, "proposals": proposals}, indent=1))
    print(f"{len(proposals)} proposals -> {work / 'proposals.json'}")
    return 0


# ------------------------------------------------------------------------------------------------ search
class RowCache:
    """Per-request hits of one prompt, kept on disk by prompt hash: a restarted search skips what it has done, and
    a candidate screened on a part of DEV only needs the rest of DEV scored."""

    def __init__(self, work: pathlib.Path, sha: str):
        self.path = work / "dev" / f"{sha}.json"
        self.d: dict[str, Any] = json.loads(self.path.read_text()) if self.path.is_file() else {"rows": {}, "server": []}

    def missing(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if r["id"] not in self.d["rows"]]

    def add(self, rows: list[dict[str, Any]], suites: dict[str, list[dict[str, Any]]], timing: dict[str, Any]) -> None:
        for suite, items in suites.items():
            for it in items:
                self.d["rows"].setdefault(it["key"], {})[suite] = it["hit"]
        self.d["server"].append(timing)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d))

    def suites(self, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """The per-request records of these rows (all must be scored), in the order of rows."""
        out: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in E.SUITES}
        for n, r in enumerate(rows):
            for suite, hit in self.d["rows"][r["id"]].items():
                out[suite].append({"i": n, "key": r["id"], "hit": hit})
        return out


def evaluate_candidate(chat: Any, c: Candidate, rows: list[dict[str, Any]], work: pathlib.Path, workers: int, tokens: int) -> dict[str, Any]:
    """Score a candidate on rows of DEV (only the ones not scored before)."""
    cache = RowCache(work, c.sha)
    todo = cache.missing(rows)
    t0 = time.time()
    if todo:
        suites, timing, _ = score(chat, c.system, todo, workers)
        cache.add(todo, suites, timing)
    suites = cache.suites(rows)
    return {"name": c.name, "sha": c.sha, "edits": list(c.edits), "chars": len(c.system), "tokens": tokens,
            "examples": list(c.examples), "note": c.note, "n": len(rows), "scores": summarize_items(suites), "suites": suites,
            "server": cache.d["server"][-1] if cache.d["server"] else {}, "seconds": round(time.time() - t0, 1)}


def family(res: list[dict[str, Any]], prefix: str, k: int) -> list[str]:
    """The edit labels of the k best single-edit results of a family ("K:", "F:", "S:"), best first."""
    mine = sorted((r for r in res if len(r["edits"]) == 1 and r["edits"][0].startswith(prefix) and not r.get("skipped")),
                  key=lambda r: (-r["scores"]["kind"], r["tokens"], r["name"]))
    return [r["edits"][0] for r in mine[:k]]


def cmd_search(a: argparse.Namespace) -> int:
    """Round 1 screens every single edit on a stratified part of DEV; round 2 scores the best of them, their
    combinations and the best placements on all of DEV, and the winner is the best eligible one."""
    term_to_exit()
    work = pathlib.Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    splits = load_splits(a.data.expanduser(), a.dev_n, a.tune_n, a.seed)
    dev, pool = splits["dev"], splits["pool"]
    screen = E.pick(dev, a.screen_n, a.seed)
    base_draft = Draft(split_prompt(runtime_prompt()))
    proposals: list[str] = []
    if a.proposals and pathlib.Path(a.proposals).expanduser().is_file():
        proposals = [p["text"] for p in json.loads(pathlib.Path(a.proposals).expanduser().read_text())["proposals"]]
    llm_blocks = {f"llm{j}": t for j, t in enumerate(proposals)}
    log = work / "search.log"

    def say(msg: str) -> None:
        print(msg, flush=True)
        with log.open("a") as f:
            f.write(msg + "\n")

    known: dict[str, Candidate] = {}
    with Serving(a.actor_gguf, a.port, threads=a.threads, memory=a.memory, parallel=a.parallel, servers=a.servers,
                 engine=a.engine, endpoint=a.endpoint) as s:
        chat = new_chat(s)
        tok: dict[str, int] = {}
        base_cand = make(base_draft)
        known[base_cand.sha] = base_cand
        count = lambda c: tok.setdefault(c.sha, chat.count_tokens(c.system))  # noqa: E731
        base_tokens = count(base_cand)
        say(f"DEV {len(dev)} rows (screen {len(screen)}) / POOL {len(pool)} / TUNE {len(splits['tune'])}, train split only; "
            f"current prompt {base_tokens} tokens, budget {budget(base_tokens, a.extra_tokens)}")

        def run(cands: list[Candidate], rows: list[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
            out = []
            for c in cands:
                known[c.sha] = c
                tokens = count(c)
                if not within_budget(tokens, base_tokens, a.extra_tokens):
                    say(f"[{stage}] {c.name:50s} {tokens:5d} tok  SKIPPED: over the token budget")
                    out.append({"name": c.name, "sha": c.sha, "edits": list(c.edits), "tokens": tokens, "skipped": "over the token budget",
                                "scores": {"kind": 0.0}, "stage": stage})
                    continue
                r = evaluate_candidate(chat, c, rows, work, a.servers * a.parallel, tokens)
                r["stage"] = stage
                d = r["scores"]
                say(f"[{stage}] {c.name:50s} {tokens:5d} tok  kind {pct(d['kind'])}  set-cap {pct(d['set_capability'])}  "
                    f"app-target {pct(d['open_app_target'])}  n={r['n']}  {r['seconds']:.0f}s")
                out.append(r)
            return out

        # round 1: the current prompt and every single edit, on the screening part of DEV
        r1 = run([base_cand] + single_edits(base_draft, pool, a.seed)[1:] + proposal_singles(base_draft, proposals), screen, "screen")
        base1 = r1[0]
        # round 2 candidates: placements of the best wording, the best of each family, their combinations
        best_k, best_f, best_s = family(r1, "K:", 2), family(r1, "F:", 2), family(r1, "S:", 1)
        stage2: list[Candidate] = [known[r["sha"]] for r in sorted((x for x in r1[1:] if not x.get("skipped")),
                                                                    key=lambda x: (-x["scores"]["kind"], x["tokens"]))[:3]]
        stage2 += combine(base_draft, pool, best_k, best_f, best_s, a.seed, llm_blocks)
        if proposals:
            best_llm = family(r1, "K:llm", a.llm_combine)
            stage2 += with_proposals(base_draft, {x.split(":")[1].split("@")[0]: llm_blocks[x.split(":")[1].split("@")[0]] for x in best_llm},
                                     (best_f or [None])[0], pool, a.seed)
        for label in best_k[:1]:
            kname = re.fullmatch(r"K:(\w+)@\w+", label).group(1)
            if kname in KIND_RULES:
                stage2 += placements(base_draft, kname)
        seen: set[str] = set()
        stage2 = [c for c in [base_cand] + stage2 if not (c.sha in seen or seen.add(c.sha))][:a.max_round2 + 1]
        say(f"round 2: {len(stage2) - 1} candidates on all {len(dev)} DEV rows")
        r2 = run(stage2, dev, "dev")
        base2 = r2[0]
        for r in r2:
            r["ineligible"] = [] if r is base2 else (["over the token budget"] if r.get("skipped") else
                                                      eligible(r["scores"], base2["scores"], r["tokens"], base_tokens, a.extra_tokens, a.max_drop))
            if r is not base2 and not r.get("skipped"):
                r["vs_base"] = paired_vs_base(base2["suites"]["kind"], r["suites"]["kind"])
        ranked = sorted(r2, key=lambda r: (bool(r["ineligible"]), -r["scores"]["kind"], r["tokens"], r["name"]))
        best = ranked[0]
        finalists = [r for r in ranked if not r["ineligible"]][:2]
        if base2 not in finalists:
            finalists.append(base2)
        for r in finalists:
            r["latency"] = latency_probe(new_chat(s, False), known[r["sha"]].system, dev, a.latency_n)
            say(f"latency {r['name']:50s} {r['tokens']} tok: cold {r['latency']['cold']['ms_p50']} ms, warm {r['latency']['warm']['ms_p50']} ms (p50)")
        best_cand = known[best["sha"]]
    (work / "best_prompt.json").write_text(json.dumps({"name": best_cand.name, "sha": best_cand.sha, "system": best_cand.system,
                                                        "edits": list(best_cand.edits), "examples": list(best_cand.examples)}, indent=1))
    (work / "best_prompt.txt").write_text(best_cand.system)
    (work / "base_prompt.txt").write_text(base_draft.render())
    strip = lambda rs: [{k: v for k, v in r.items() if k != "suites"} for r in rs]  # noqa: E731
    (work / "search.json").write_text(json.dumps({
        "dev_rows": len(dev), "screen_rows": len(screen), "seed": a.seed, "extra_tokens": a.extra_tokens, "max_drop_pts": a.max_drop,
        "base_tokens": base_tokens, "best": best["name"], "best_vs_base_on_dev": best.get("vs_base"),
        "screen": strip(r1), "dev": strip(ranked)}, indent=1))
    d, b = best["scores"], base2["scores"]
    say(f"best on DEV: {best['name']}  kind {pct(d['kind'])} vs current {pct(b['kind'])}  (set-cap {pct(d['set_capability'])} vs {pct(b['set_capability'])}, "
        f"app-target {pct(d['open_app_target'])} vs {pct(b['open_app_target'])})  {best.get('vs_base')}")
    return 0


def cmd_constrained(a: argparse.Namespace) -> int:
    """Round 2: maximise DEV kind accuracy subject to set-capability and open_app-target accuracy >= the current
    prompt's on DEV (--max-drop 0) and tokens <= the budget. Every candidate is scored on all of DEV."""
    term_to_exit()
    work = pathlib.Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    splits = load_splits(a.data.expanduser(), a.dev_n, a.tune_n, a.seed)
    dev, pool = splits["dev"], splits["pool"]
    base_draft = Draft(split_prompt(runtime_prompt()))
    log = work / "search.log"

    def say(msg: str) -> None:
        print(msg, flush=True)
        with log.open("a") as f:
            f.write(msg + "\n")

    cands = [make(base_draft)] + constrained_candidates(base_draft, pool, a.seed)
    known = {c.sha: c for c in cands}
    with Serving(a.actor_gguf, a.port, threads=a.threads, memory=a.memory, parallel=a.parallel, servers=a.servers,
                 engine=a.engine, endpoint=a.endpoint) as s:
        chat = new_chat(s)
        base_tokens = chat.count_tokens(cands[0].system)
        limit = budget(base_tokens, a.extra_tokens)
        say(f"round 2: DEV {len(dev)} rows, train split only; current prompt {base_tokens} tokens, budget {limit}; "
            f"constraint: set-capability and open_app-target >= current on DEV")
        results = []
        for c in cands:
            tokens = chat.count_tokens(c.system)
            if not within_budget(tokens, base_tokens, a.extra_tokens):
                say(f"[r2] {c.name:70s} {tokens:5d} tok  SKIPPED: over the token budget {limit}")
                results.append({"name": c.name, "sha": c.sha, "edits": list(c.edits), "tokens": tokens, "skipped": "over the token budget",
                                "scores": {"kind": 0.0}, "ineligible": ["over the token budget"]})
                continue
            r = evaluate_candidate(chat, c, dev, work, a.servers * a.parallel, tokens)
            results.append(r)
            d = r["scores"]
            say(f"[r2] {c.name:70s} {tokens:5d} tok  kind {pct(d['kind'])}  set-cap {pct(d['set_capability'])}  "
                f"app-target {pct(d['open_app_target'])}  {r['seconds']:.0f}s")
    base_res = results[0]
    base_res["ineligible"] = []
    for r in results[1:]:
        if not r.get("skipped"):
            r["ineligible"] = eligible(r["scores"], base_res["scores"], r["tokens"], base_tokens, a.extra_tokens, a.max_drop)
            r["vs_base"] = paired_vs_base(base_res["suites"]["kind"], r["suites"]["kind"])
    ranked = constrained_ranking(results)
    best = ranked[0]
    best_cand = known[best["sha"]]
    (work / "best_prompt.json").write_text(json.dumps({"name": best_cand.name, "sha": best_cand.sha, "system": best_cand.system,
                                                        "edits": list(best_cand.edits), "examples": list(best_cand.examples)}, indent=1))
    (work / "best_prompt.txt").write_text(best_cand.system)
    (work / "base_prompt.txt").write_text(base_draft.render())
    (work / "search.json").write_text(json.dumps({
        "round": 2, "dev_rows": len(dev), "seed": a.seed, "extra_tokens": a.extra_tokens, "max_drop_pts": a.max_drop,
        "base_tokens": base_tokens, "best": best["name"], "best_vs_base_on_dev": best.get("vs_base"),
        "dev": [{k: v for k, v in r.items() if k != "suites"} for r in ranked]}, indent=1))
    for r in ranked:
        say(f"rank {r['name']:70s} kind {pct(r['scores']['kind'])}  {'; '.join(r['ineligible']) or 'eligible'}")
    say(f"best on DEV under the constraints: {best['name']}  {best.get('vs_base')}")
    return 0


# ------------------------------------------------------------------------------------------------ final
def cmd_final(a: argparse.Namespace) -> int:
    """The only place the held-out split is opened: the winner and the current prompt, once each, per request."""
    term_to_exit()
    work = pathlib.Path(a.work).expanduser()
    done = work / "final" / "done.json"
    if done.is_file() and not a.force:
        raise SystemExit(f"{done} exists: the held-out split was already used for this search. --force to run it again "
                         "(and say so in the report)")
    best = json.loads((work / "best_prompt.json").read_text())
    base_system = (work / "base_prompt.txt").read_text()
    if base_system != runtime_prompt():
        raise SystemExit("the runtime prompt changed since the search: run the search again")
    if best["system"] == base_system:
        out = work / "final"
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps({"gate_promote": False, "reason": "no candidate beat the current prompt on DEV; "
                                                      "the held-out split was not used"}, indent=1))
        print("no candidate beat the current prompt on DEV: nothing to take to the held-out split. KEEP the current prompt")
        return 1
    held = G.read_jsonl(a.data.expanduser() / G.HELDOUT_FILE)
    splits = load_splits(a.data.expanduser(), a.dev_n, a.tune_n, a.seed)
    check_separation(splits, held)
    index = {r["id"]: n for n, r in enumerate(held)}
    out = work / "final"
    out.mkdir(parents=True, exist_ok=True)
    reps: dict[str, dict[str, Any]] = {}
    with Serving(a.actor_gguf, a.port, threads=a.threads, memory=a.memory, parallel=a.parallel, servers=a.servers,
                 engine=a.engine, endpoint=a.endpoint) as s:
        chat = new_chat(s)
        for label, system in (("base", base_system), ("candidate", best["system"])):
            t0 = time.time()
            adapter = E.ActorAdapter(chat, system)
            chat.meta.clear()
            rep = E.evaluate(adapter, held, workers=a.servers * a.parallel, progress=False, raw_out=out / f"{label}.raw.jsonl", index=index)
            rep["server"] = E.timing_summary(chat.meta)
            rep["prompt"] = {"label": label, "name": best["name"] if label == "candidate" else "base", "sha1": E.prompt_sha(system),
                             "chars": len(system), "tokens": chat.count_tokens(system)}
            rep["model"] = {"label": label, "adapter": "actor", "schema": "runtime", "gpu_layers": 0}
            rep["heldout"] = {"file": G.HELDOUT_FILE, "rows": len(held)}
            path = out / f"{label}.json"
            path.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
            E.write_suite_files(rep, path)
            reps[label] = rep
            print(E.table(label, rep), f"\n({time.time() - t0:.0f}s)", flush=True)
        one = new_chat(s, False)
        lat = {"base": latency_probe(one, base_system, splits["tune"], a.latency_n),
               "candidate": latency_probe(one, best["system"], splits["tune"], a.latency_n)}
    done.write_text(json.dumps({"used_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "candidate": best["name"], "sha": best["sha"]}))
    gate = subprocess.run([sys.executable, str(ROOT / "tools/bench/promotion_gate.py"),
                           "--target", "kind", str(out / "base.json"), str(out / "candidate.json"),
                           "--guard", "set_capability", str(out / "base.set_capability.json"), str(out / "candidate.set_capability.json"),
                           "--guard", "open_app_target", str(out / "base.open_app_target.json"), str(out / "candidate.open_app_target.json")],
                          capture_output=True, text=True)
    (out / "gate.json").write_text(gate.stdout)
    summary = {"candidate": best["name"], "base_prompt": reps["base"]["prompt"], "candidate_prompt": reps["candidate"]["prompt"],
               "latency": lat, "by_kind": {k: {"base": reps["base"][k], "candidate": reps["candidate"][k]} for k in E.KINDS},
               "overall": {"base": reps["base"]["kind_acc"], "candidate": reps["candidate"]["kind_acc"]},
               "open_app_misuse": {"base": reps["base"]["open_app_misuse"], "candidate": reps["candidate"]["open_app_misuse"]},
               "gate_promote": gate.returncode == 0, "gate": json.loads(gate.stdout) if gate.stdout.strip() else gate.stderr}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(gate.stdout)
    print("GATE:", "PROMOTE" if gate.returncode == 0 else "KEEP the current prompt")
    return gate.returncode


# ------------------------------------------------------------------------------------------------ inspect
def cmd_candidates(a: argparse.Namespace) -> int:
    splits = load_splits(a.data.expanduser(), a.dev_n, a.tune_n, a.seed)
    base = Draft(split_prompt(runtime_prompt()))
    base_tokens = approx_tokens(base.render())
    cands = single_edits(base, splits["pool"], a.seed)
    print(f"dev {len(splits['dev'])}  tune {len(splits['tune'])}  pool {len(splits['pool'])}  (train only)")
    for c in cands:
        t = approx_tokens(c.system)
        print(f"{c.sha}  ~{t:5d} tok ({t - base_tokens:+5d})  {c.name}")
    if a.show:
        c = next(c for c in cands if c.name == a.show)
        print("\n" + c.system)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", required=True, type=pathlib.Path, help="folder written by gen_intent_kinds.py")
        p.add_argument("--dev-n", type=int, default=DEV_ROWS)
        p.add_argument("--tune-n", type=int, default=TUNE_ROWS)
        p.add_argument("--seed", type=int, default=SEED)

    def serving(p: argparse.ArgumentParser) -> None:
        p.add_argument("--work", required=True, type=pathlib.Path, help="folder for results (not in the repo)")
        p.add_argument("--serve", default="auto", help="(kept for symmetry with intent_kinds_eval; the actor GGUF is --actor-gguf)")
        p.add_argument("--actor-gguf", default="auto", help="'auto' = the installed Actor-lite")
        p.add_argument("--endpoint", default="", help="use a server that is already running (.../v1) instead of starting one")
        p.add_argument("--engine", default="")
        p.add_argument("--port", type=int, default=8197)
        p.add_argument("--servers", type=int, default=8, help="llama-server units (servers x threads <= 8)")
        p.add_argument("--threads", type=int, default=1, help="threads per server")
        p.add_argument("--parallel", type=int, default=1, help="slots per server")
        p.add_argument("--memory", default="3G", help="MemoryMax per server unit")
        p.add_argument("--latency-n", type=int, default=12, help="requests per latency probe")

    p = sub.add_parser("candidates", help="list the systematic candidates (no model)")
    common(p)
    p.add_argument("--show", default="", help="print the prompt of the candidate with this name")
    p = sub.add_parser("propose", help="ask a larger local model for rule blocks, from the mistakes on TUNE rows")
    common(p)
    serving(p)
    p.add_argument("--proposer-gguf", required=True)
    p.add_argument("--proposer-memory", default="8G")
    p.add_argument("--proposals", type=int, default=6)
    p = sub.add_parser("search", help="score the candidates on DEV and pick the best")
    common(p)
    serving(p)
    p.add_argument("--proposals", default="", help="proposals.json written by `propose`")
    p.add_argument("--screen-n", type=int, default=160, help="round 1 scores every single edit on this many DEV rows")
    p.add_argument("--max-round2", type=int, default=11, help="most candidates (besides the current prompt) scored on all of DEV")
    p.add_argument("--llm-combine", type=int, default=2, help="proposals that are also tried next to the best few-shot block")
    p.add_argument("--extra-tokens", type=int, default=450, help="token budget: the current prompt plus this many")
    p.add_argument("--max-drop", type=float, default=1.0, help="largest DEV drop (points) of set-capability or open_app-target accuracy")
    p = sub.add_parser("constrained", help="round 2: best DEV kind accuracy with set-capability and open_app-target no worse than the current prompt")
    common(p)
    serving(p)
    p.add_argument("--extra-tokens", type=int, default=291, help="token budget: the current prompt plus this many (291 = the round-1 winner's 921)")
    p.add_argument("--max-drop", type=float, default=0.0, help="largest DEV drop (points) of set-capability or open_app-target accuracy")
    p = sub.add_parser("final", help="the winner vs the current prompt on the full held-out split, then promotion_gate.py")
    common(p)
    serving(p)
    p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return {"candidates": cmd_candidates, "propose": cmd_propose, "search": cmd_search, "constrained": cmd_constrained, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
