#!/usr/bin/env python3
"""Merge S1 v3 training data: regenerated templates + mapped real data + local-LLM paraphrases.

    python3 tools/datasets/real/build_v3.py --gen /root/obuntu-models/s1v3-data/gen \
        --real /root/obuntu-models/s1v3-data/real --para /root/obuntu-models/s1v3-data/paraphrases.jsonl \
        --out /root/obuntu-models/s1v3-data

Output is the layout tools/training/train_s1.py reads (actions/actions.jsonl, actions/utterances.jsonl,
router/router.jsonl). Train it with --non_act_weight 1: the template non-act rows are already repeated
--template-non-act-weight times here, and real non-act rows (many) are not repeated.

  * template rows keep their family splits (train/dev/test); the test split stays template-only so it
    is comparable with v2.
  * real rows: train/dev only (map_intents already removed anything matching a held-out row);
    non-act rows capped per source intent so no one intent dominates; act rows only when `verified`.
  * paraphrases: train only; families whose seed phrase matches a held-out row are dropped whole.
  * inputs under an EVAL_ONLY folder are refused (tools/datasets/decontam.py).
  * any template/paraphrase train or dev row whose text key matches a held-out eval row (SLURP test,
    MASSIVE test, HWU64 test, CLINC test, SNIPS validate, the hand-written British set) is removed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil
import sys
from collections import Counter, defaultdict
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import decontam  # noqa: E402
from map_intents import keys  # noqa: E402

BRITISH = HERE / "eval/british_eval.jsonl"
CAPS = {"slurp_family": 250, "clinc150": 60, "snips": 150}
DEV_CAPS = {"slurp_family": 40, "clinc150": 10, "snips": 30}
GROUP = {"slurp": "slurp_family", "slurp_synth": "slurp_family", "massive": "slurp_family", "hwu64": "slurp_family",
         "clinc150": "clinc150", "snips": "snips"}


def read_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def heldout_keys(real: pathlib.Path) -> set[str]:
    out: set[str] = set()
    files = list((real / "eval").glob("*.jsonl"))
    if BRITISH.is_file():
        files.append(BRITISH)
    for p in files:
        for r in read_jsonl(p):
            out.update(keys(r["text"]))
    return out


def build(gen: pathlib.Path, real: pathlib.Path, para: pathlib.Path | None, out: pathlib.Path, *,
          non_act_weight: int = 6, real_act_weight: int = 2, seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    decontam.guard_paths([gen / "actions/utterances.jsonl", gen / "router/router.jsonl", real / "train.jsonl",
                          real / "dev.jsonl"] + ([para] if para else []))
    held = heldout_keys(real)
    eval_sources = [real / "eval"] + ([BRITISH] if BRITISH.is_file() else [])
    dc = decontam.Decontaminator(eval_sources)   # exact normalised text, as decontam.py check does
    stats: dict[str, Any] = {"removed_template_heldout": 0}

    def leaks(text: str) -> bool:
        return any(k in held for k in keys(text)) or not dc.keep({"text": text})

    (out / "actions").mkdir(parents=True, exist_ok=True)
    (out / "router").mkdir(parents=True, exist_ok=True)
    shutil.copy(gen / "actions/actions.jsonl", out / "actions/actions.jsonl")
    utts = []
    for u in read_jsonl(gen / "actions/utterances.jsonl"):
        if leaks(u["text"]):
            stats["removed_template_heldout"] += 1
            continue
        utts.append(u)
    stats["template_utterances"] = len(utts)
    real_train, real_dev = read_jsonl(real / "train.jsonl"), read_jsonl(real / "dev.jsonl")
    n_real_act = Counter()
    for split, rows in (("train", real_train), ("dev", real_dev)):
        for r in rows:
            if r["route"] == "act" and r["verified"]:
                for _ in range(real_act_weight if split == "train" else 1):
                    utts.append({"text": r["text"], "action_id": r["intent"], "slots": r["slots"], "argv": r["argv"],
                                 "safety": r["safety"], "template": f"real:{r['source']}", "split": split,
                                 "noise": False, "source": f"real:{r['source']}"})
                n_real_act[split] += 1
    stats["real_act_unique"] = dict(n_real_act)
    n_para = 0
    bad_seeds: set[str] = set()
    if para and para.exists():
        for p in read_jsonl(para):
            # a paraphrase of a seed that is itself a held-out utterance counts as leakage: drop the whole family
            if leaks(p.get("seed", "")):
                bad_seeds.add(p["seed"])
                continue
            if not leaks(p["text"]):
                utts.append(p)
                n_para += 1
    stats["paraphrases"] = n_para
    stats["paraphrase_seeds_dropped_as_heldout"] = sorted(bad_seeds)
    with (out / "actions/utterances.jsonl").open("w", encoding="utf-8") as f:
        for u in utts:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    router = []
    for r in read_jsonl(gen / "router/router.jsonl"):
        if r["route"] == "act":
            router.append(r)           # train_s1 skips these (act rows come from utterances)
            continue
        if leaks(r["text"]):
            stats["removed_template_heldout"] += 1
            continue
        for _ in range(non_act_weight if r["split"] == "train" else 1):
            router.append(r)
    stats["template_router_rows"] = len(router)
    by_int: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for split, rows in (("train", real_train), ("dev", real_dev)):
        for r in rows:
            if r["route"] != "act":
                by_int[(split, GROUP[r["source"]], r["src_intent"])].append(r)
    n_real = Counter()
    for (split, group, _), rows in sorted(by_int.items()):
        cap = (CAPS if split == "train" else DEV_CAPS)[group]
        for r in (rng.sample(rows, cap) if len(rows) > cap else rows):
            router.append({"text": r["text"], "route": r["route"], "action": None, "confirm": False,
                           "needs_screen": r["perception"] != "none", "perception": r["perception"],
                           "job": None if r["job"] == "none" else r["job"], "origin": f"real:{r['source']}",
                           "split": split})
            n_real[f"{split}:{r['route']}"] += 1
    stats["real_non_act"] = dict(sorted(n_real.items()))
    rng.shuffle(router)
    with (out / "router/router.jsonl").open("w", encoding="utf-8") as f:
        for r in router:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["router_rows"] = len(router)
    (out / "build_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=pathlib.Path, required=True)
    ap.add_argument("--real", type=pathlib.Path, required=True)
    ap.add_argument("--para", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--template-non-act-weight", type=int, default=6)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.gen, a.real, a.para, a.out, non_act_weight=a.template_non_act_weight), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
