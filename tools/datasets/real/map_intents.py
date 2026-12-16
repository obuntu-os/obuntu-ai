#!/usr/bin/env python3
"""Map real intent datasets (SLURP, MASSIVE en-US, HWU64, CLINC150, SNIPS) onto S1 labels.

    python3 tools/datasets/real/map_intents.py --raw /root/obuntu-models/real-data \
        --actions /root/obuntu-models/s1v3-data/gen/actions/actions.jsonl --out /root/obuntu-models/s1v3-data/real

The table is intent_map.json (one entry per source intent, with a reason). Conservative rule: a source
intent becomes route "act" only when an Obuntu action does exactly that; the per-example rules below
pick the slots (volume direction, media command...) and anything ambiguous falls back to a non-act
route or is dropped. Every act row gets `verified` = s1_slots reproduces the same argv from the words;
unverified act rows are kept in the eval sets (they are real requests) but never trained on.

Splits / leakage:
  held-out, scored (never trained): SLURP test, a 20 % slice of MASSIVE test (hash of id), CLINC150 test +
  oos_test, HWU64 KFold_1 test (the PolyAI/DialoGLUE benchmark split).
  held-out, exclusion only (never trained, not scored): the rest of MASSIVE test (MASSIVE en-US *is* the
  SLURP text: its test ~= SLURP test), SNIPS validate_* (its benchmark test).
  train: SLURP train + train_synthetic, MASSIVE train, HWU64 (minus IRR rows and minus its test split),
         CLINC train + oos_train, SNIPS train_full.
  dev:   SLURP devel, MASSIVE dev, CLINC val + oos_val (model selection only).
  OUT/eval gets an EVAL_ONLY marker (tools/datasets/decontam.py refuses to train on it).
  Any train/dev row whose normalised text or bag of content words matches a held-out row is removed.

Writes OUT/train.jsonl, OUT/dev.jsonl, OUT/eval/*.jsonl (+ EVAL_ONLY), OUT/stats.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any, Iterator

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))
sys.path.insert(0, str(HERE.parent))
import gen_actions  # noqa: E402
import s1_slots  # noqa: E402

MAP_PATH = HERE / "intent_map.json"
STOPWORDS = {"please", "hey", "olly", "alexa", "siri", "google", "can", "could", "would", "you", "the", "a", "an",
             "me", "my", "i", "to", "for", "now", "ok", "okay", "will", "just", "some", "is", "it"}


# ------------------------------------------------------------------ text keys (dedupe / leakage)
def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()   # same as decontam.norm_text


def bag(text: str) -> str:
    return " ".join(sorted({w for w in norm(text).split() if w not in STOPWORDS}))


def keys(text: str) -> tuple[str, str]:
    return norm(text), "bag:" + bag(text)


# ------------------------------------------------------------------ per-example rules
UP = r"\b(up|louder|increase|increased|raise|higher|boost|crank)\b"
DOWN = r"\b(down|lower|quieter|decrease|decreased|reduce|softer)\b"
PCT = re.compile(r"\b(?:to|at)\s+((?:\w+[ -]){0,2}?\w+)\s*(?:%|percent|per cent)")
GENERIC_PLAY = re.compile(r"^(?:(?:please|can you|could you|would you|hey|ok|okay)\s+)*(?:play|resume|start|unpause|put on|turn on)"
                          r"(?:\s+(?:some|the|my|a))?(?:\s+(?:music|songs|song|tunes|track))?(?:\s+(?:please|for me|now|again))*$")
QUESTION = re.compile(r"^(?:what|which|who|when|where|how|is|are|do|does)\b")


def _pct(low: str) -> int | None:
    m = PCT.search(low)
    if not m:
        return None
    n = s1_slots._number(m.group(1))
    return n if n is not None and 0 <= n <= 100 else None


def rule_volume(low: str, entry: dict) -> tuple[str, dict] | None:
    if re.search(r"\b(max|maximum|min|minimum|full)\b", low):
        return None                                   # "to max": not a 10 % step, not an exact set
    pct = _pct(low)
    if pct is not None:
        return "os.volume_set", {"pct": pct}
    if s1_slots._number(low) is not None:
        return None                                   # "by twenty percent", "two notches": step size unknown
    return entry["action"], dict(entry["slots"])


def rule_mute(low: str, entry: dict) -> tuple[str, dict] | None:
    if not re.search(r"\b(un-?)?mute\b", low) and re.search(r"\b(talk|talking|speak|speaking|respond|answer|say)\b", low):
        return None                                   # "stop talking" is about the assistant: stop route
    return "os.mute", {"state": "unmute" if re.search(r"\bunmute\b|\bun-mute\b", low) else "mute"}


def rule_volume_other(low: str, entry: dict) -> tuple[str, dict] | None:
    pct = _pct(low)
    return ("os.volume_set", {"pct": pct}) if pct is not None and "volume" in low else None


def rule_clinc_volume(low: str, entry: dict) -> tuple[str, dict] | None:
    if re.search(r"\bunmute\b", low):
        return "os.mute", {"state": "unmute"}
    if re.search(r"\b(mute|silence)\b", low):
        return "os.mute", {"state": "mute"}
    pct = _pct(low)
    if pct is not None:
        return "os.volume_set", {"pct": pct}
    if s1_slots._number(low) is not None or re.search(r"\b(max|maximum|min|minimum)\b", low):
        return None                                   # CLINC uses a 0-10 scale: "volume to 4" is ambiguous
    up, down = re.search(UP, low), re.search(DOWN, low)
    if bool(up) == bool(down):
        return None
    return "os.volume_step", {"dir": "up" if up else "down"}


def rule_media(low: str, entry: dict) -> tuple[str, dict] | None:
    if QUESTION.search(low) or re.search(r"\b(repeat|shuffle|loop|again|replay|after|add|queue|list)\b", low):
        return None
    if s1_slots._number(low) is not None:
        return None                                   # "skip two songs": not one playerctl call
    if re.search(r"\b(next|skip)\b", low):
        return "os.media", {"cmd": "next"}
    if re.search(r"\b(previous|go back|last song|last track)\b", low):
        return "os.media", {"cmd": "previous"}
    if re.search(r"\b(resume|unpause|continue)\b", low):
        return "os.media", {"cmd": "play"}
    if re.search(r"\b(pause|stop)\b", low) and not re.search(r"\bstop (?:after|repeating)\b", low):
        return "os.media", {"cmd": "pause"}
    return None


def rule_play_music(low: str, entry: dict, entities: list[str]) -> tuple[str, dict] | None:
    if entities:
        return None                                   # a song / artist / playlist / app is named
    if GENERIC_PLAY.match(low):
        return "os.media", {"cmd": "play"}
    m = rule_media(low, entry)
    return m if m and m[1]["cmd"] in ("next", "previous") else None


def rule_datetime(low: str, entry: dict, entities: list[str]) -> str:
    return "fast" if set(entities) & {"place_name", "time_zone", "event_name", "timeofday"} else "none"


# ------------------------------------------------------------------ labelling
class Mapper:
    def __init__(self, actions: dict[str, dict], table: dict[str, Any] | None = None):
        self.acts = actions
        self.table = table or json.loads(MAP_PATH.read_text())

    def entry(self, group: str, intent: str) -> dict | None:
        return self.table[group].get(intent)

    def _non_act(self, route: str, job: str | None) -> dict:
        return {"route": route, "job": job or "none", "perception": "atspi" if route == "pilot" else "none",
                "intent": "none", "argv": None, "safety": "safe", "verified": None}

    def label(self, group: str, intent: str, text: str, entities: list[str] | None = None) -> dict | None:
        """S1 labels for one real example, or None when the example is dropped."""
        e = self.entry(group, intent)
        if e is None:
            raise KeyError(f"{group}:{intent} has no mapping")
        entities = entities or []
        low = norm(text)
        if e["route"] == "drop":
            return None
        if e["route"] != "act":
            job = e.get("job")
            if e.get("rule") == "datetime":
                job = rule_datetime(low, e, entities)
            return self._non_act(e["route"], job)
        rule = e.get("rule")
        if rule is None:
            pick = (e["action"], dict(e.get("slots") or {}))
        elif rule == "play_music":
            pick = rule_play_music(low, e, entities)
        else:
            pick = RULES[rule](low, e)
        if pick is None:
            fb = e.get("fallback", "drop")
            return None if fb == "drop" else self._non_act(fb["route"], fb.get("job"))
        aid, slots = pick
        a = self.acts[aid]
        argv = gen_actions.resolve_argv(a, slots)
        got, _, complete = s1_slots.argv_for(a, text)
        return {"route": "act", "job": "none", "perception": "none", "intent": aid, "slots": slots, "argv": argv,
                "safety": a.get("safety", "safe"), "verified": bool(complete and got == argv)}


RULES = {"volume": rule_volume, "mute": rule_mute, "volume_other": rule_volume_other,
         "clinc_volume": rule_clinc_volume, "media": rule_media}


# ------------------------------------------------------------------ source readers
def _ents_annot(annot: str) -> list[str]:
    return re.findall(r"\[(\w+)\s*:", annot or "")


def read_slurp(raw: pathlib.Path) -> Iterator[dict]:
    for name, split in (("train", "train"), ("train_synthetic", "train"), ("devel", "dev"), ("test", "heldout")):
        for ln in (raw / f"slurp/{name}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            yield {"source": "slurp" + ("_synth" if name == "train_synthetic" else ""), "group": "slurp_family",
                   "split": split, "text": r["sentence"], "intent": f"{r['scenario']}_{r['action']}",
                   "entities": [x["type"] for x in r.get("entities") or []], "id": f"slurp-{r['slurp_id']}",
                   "audio": [x["file"] for x in r.get("recordings") or []][:2] if split == "heldout" else None}


def massive_slice(rid: str) -> bool:
    return int(hashlib.sha1(f"massive-{rid}".encode()).hexdigest()[:8], 16) % 5 == 0


def read_massive(raw: pathlib.Path) -> Iterator[dict]:
    for ln in (raw / "massive/en-US.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        split = {"train": "train", "dev": "dev"}.get(r["partition"])
        if r["partition"] == "test":   # the rest of MASSIVE test: eval-only exclusion list, never trained on
            split = "heldout" if massive_slice(r["id"]) else "heldout_excl"
        if split is None:
            continue
        yield {"source": "massive", "group": "slurp_family", "split": split, "text": r["utt"], "intent": r["intent"],
               "entities": _ents_annot(r.get("annot_utt", "")), "id": f"massive-{r['id']}"}


def hwu64_test_ids(raw: pathlib.Path) -> set[str]:
    ids = set()
    for p in sorted((raw / "hwu64/kfold1_test").glob("*.csv")):
        with p.open(encoding="utf-8", errors="replace") as f:
            ids.update(r["answerid"] for r in csv.DictReader(f, delimiter=";"))
    return ids


def read_hwu64_test(raw: pathlib.Path) -> Iterator[dict]:
    """HWU64 benchmark test split (KFold_1, PolyAI/DialoGLUE): evaluation only."""
    for p in sorted((raw / "hwu64/kfold1_test").glob("*.csv")):
        with p.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter=";"):
                text = (r.get("answer_from_user") or r.get("answer_from_anno") or "").strip()
                if text:
                    yield {"source": "hwu64_test", "group": "slurp_family", "split": "heldout", "text": text,
                           "intent": f"{r['scenario']}_{r['intent']}", "entities": _ents_annot(r.get("answer_annotation", "")),
                           "id": f"hwu-{r['answerid']}", "alt_text": r.get("answer_from_anno")}


def read_hwu64(raw: pathlib.Path) -> Iterator[dict]:
    test_ids = hwu64_test_ids(raw)
    with (raw / "hwu64/NLU-Data-Home-Domain-Annotated-All.csv").open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if (r.get("status") or "").startswith("IRR") or not (r.get("answer") or "").strip():
                continue          # IRR = annotators marked the answer irrelevant to the prompt
            if r["answerid"] in test_ids:
                continue          # in the HWU64 benchmark test split: never trained on
            yield {"source": "hwu64", "group": "slurp_family", "split": "train", "text": r["answer"].strip(),
                   "intent": f"{r['scenario']}_{r['intent']}", "entities": _ents_annot(r.get("answer_annotation", "")),
                   "id": f"hwu-{r['userid']}-{r['answerid']}"}


def read_clinc(raw: pathlib.Path) -> Iterator[dict]:
    d = json.loads((raw / "clinc150/data_full.json").read_text(encoding="utf-8"))
    for part, split in (("train", "train"), ("oos_train", "train"), ("val", "dev"), ("oos_val", "dev"),
                        ("test", "heldout"), ("oos_test", "heldout")):
        for k, (text, intent) in enumerate(d[part]):
            yield {"source": "clinc150", "group": "clinc150", "split": split, "text": text, "intent": intent,
                   "entities": [], "id": f"clinc-{part}-{k}"}


def read_snips(raw: pathlib.Path) -> Iterator[dict]:
    for p in sorted((raw / "snips").glob("*.json")):
        split = "train" if p.name.startswith("train_") else "heldout_excl"   # validate_* = SNIPS benchmark test
        d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        for intent, items in d.items():
            for k, it in enumerate(items):
                text = "".join(x["text"] for x in it["data"]).strip()
                ents = [x["entity"] for x in it["data"] if x.get("entity")]
                yield {"source": "snips", "group": "snips", "split": split, "text": text, "intent": intent,
                       "entities": ents, "id": f"snips-{p.stem}-{k}"}


READERS = (read_slurp, read_massive, read_hwu64, read_hwu64_test, read_clinc, read_snips)


# ------------------------------------------------------------------ build
def build(raw: pathlib.Path, actions_path: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    acts = {a["id"]: a for a in (json.loads(x) for x in actions_path.read_text().splitlines() if x.strip())}
    m = Mapper(acts)
    rows = [r for reader in READERS for r in reader(raw)]
    stats: dict[str, Any] = {"read": Counter(f"{r['source']}:{r['split']}" for r in rows)}
    labelled, dropped = [], Counter()
    for r in rows:
        lab = m.label(r["group"], r["intent"], r["text"], r["entities"])
        if lab is None:
            dropped[f"{r['group']}:{r['intent']}"] += 1
            continue
        labelled.append({**r, "src_intent": r["intent"], **lab})
    held = [r for r in labelled if r["split"] == "heldout"]
    excl = [r for r in rows if r["split"] in ("heldout", "heldout_excl")]   # labelled or not: never train on them
    held_keys = {k for r in excl for t in (r["text"], r.get("alt_text")) if t for k in keys(t)}
    train_keys: set[str] = set()
    out_rows: dict[str, list[dict]] = {"train": [], "dev": []}
    leak = Counter()
    seen: set[str] = set()
    for split in ("train", "dev"):
        for r in (x for x in labelled if x["split"] == split):
            k = keys(r["text"])
            if k[0] in held_keys or k[1] in held_keys:
                leak[f"{r['source']}:{split}"] += 1
                continue
            if k[0] in seen or (split == "dev" and (k[0] in train_keys or k[1] in train_keys)):
                continue
            seen.add(k[0])
            if split == "train":
                train_keys.update(k)
            out_rows[split].append(r)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(exist_ok=True)
    (out / "eval/EVAL_ONLY").write_text("Held-out benchmark/test rows: evaluation only, never train on them.\n")
    fields = ("text", "route", "job", "perception", "intent", "slots", "argv", "safety", "verified", "source",
              "src_intent", "entities", "id", "audio", "alt_text")

    def dump(p: pathlib.Path, rs: list[dict]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps({k: r[k] for k in fields if r.get(k) is not None or k in ("argv", "verified")},
                                   ensure_ascii=False) + "\n")

    for split, rs in out_rows.items():
        dump(out / f"{split}.jsonl", rs)
    evals = {"slurp_test": [r for r in held if r["source"] == "slurp"],
             "massive_heldout": [r for r in held if r["source"] == "massive"],
             "clinc_test": [r for r in held if r["source"] == "clinc150"],
             "hwu64_test": [r for r in held if r["source"] == "hwu64_test"],
             # exclusion lists only (not scored): rest of MASSIVE test (= SLURP test text), SNIPS validate (its test)
             "massive_test_rest": [r for r in labelled if r["split"] == "heldout_excl" and r["source"] == "massive"],
             "snips_validate": [r for r in labelled if r["split"] == "heldout_excl" and r["source"] == "snips"]}
    for name, rs in evals.items():
        dump(out / "eval" / f"{name}.jsonl", rs)
    stats.update({
        "dropped_by_mapping": dict(dropped.most_common()), "removed_as_heldout_leak": dict(leak),
        "train": len(out_rows["train"]), "dev": len(out_rows["dev"]),
        "train_by_route": dict(Counter(r["route"] for r in out_rows["train"])),
        "train_act_verified": sum(1 for r in out_rows["train"] if r["route"] == "act" and r["verified"]),
        "train_act_unverified": sum(1 for r in out_rows["train"] if r["route"] == "act" and not r["verified"]),
        "train_by_source": dict(Counter(r["source"] for r in out_rows["train"])),
        "eval": {n: {"rows": len(rs), "by_route": dict(Counter(r["route"] for r in rs)),
                     "act_verified": sum(1 for r in rs if r["route"] == "act" and r["verified"])} for n, rs in evals.items()},
    })
    stats["read"] = dict(stats["read"])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/real-data"))
    ap.add_argument("--actions", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.raw, a.actions, a.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
