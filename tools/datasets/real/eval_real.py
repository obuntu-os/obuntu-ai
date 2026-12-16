#!/usr/bin/env python3
"""Evaluate shipped S1 models on REAL held-out requests through the Rust runner (`obuntu-s1 serve`).

    python3 tools/datasets/real/eval_real.py --model v2=/root/obuntu-models/s1v2/onnx \
        --model v3=/root/obuntu-models/s1v3/onnx --data /root/obuntu-models/s1v3-data \
        --out /root/obuntu-models/s1v3/eval_real.json

`obuntu-s1 serve` reads ONE PLAIN-TEXT line per request and answers one JSON line. Slots are filled the
way the runtime does it (tools/training/s1_slots.py), so "fires" means: a command would really run.

Per eval set and gate (0.0 / 0.5 / 0.7):
  route_acc        argmax route == gold route (no gate)
  fires            route act, min(p_route, p_intent) >= gate, intent != none, slots complete
  act_precision    fires whose argv == gold argv / fires
  act_recall       correct fires / gold act rows
  wrong_act        fires that are wrong (gold not act, or other argv) - the number that must stay ~0
  wrong_act_rate   wrong_act / rows
  wrong_act_nonact fires on rows whose gold route is not act (e.g. "dim the lights" -> screen brightness)
  ece              expected calibration error of the route head (10 bins)
Sets: SLURP test (UK-recorded), MASSIVE held-out slice, HWU64 KFold_1 test, CLINC150 test (+oos), hand-written British set,
template test split (data dir, as train_s1 sees it).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from collections import Counter
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))
sys.path.insert(0, str(HERE.parent))
import gen_actions  # noqa: E402
import s1_slots  # noqa: E402

GATES = (0.0, 0.5, 0.7)


def read_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_sets(data: pathlib.Path, acts: dict[str, dict]) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    for name in ("slurp_test", "massive_heldout", "hwu64_test", "clinc_test"):
        sets[name] = [{"text": r["text"], "route": r["route"], "job": r.get("job", "none"), "argv": r.get("argv"),
                       "src": r.get("src_intent")} for r in read_jsonl(data / "real/eval" / f"{name}.jsonl")]
    brit_path = HERE / "eval/british_eval.jsonl"
    if brit_path.is_file():
        brit = []
        for r in read_jsonl(brit_path):
            argv = gen_actions.resolve_argv(acts[r["action"]], r["slots"]) if r["route"] == "act" else None
            brit.append({"text": r["text"], "route": r["route"], "job": r.get("job", "none"), "argv": argv, "src": "british"})
        sets["british_hand"] = brit
    import train_s1 as T  # noqa: PLC0415  (torch import only needed here)
    ex, _, _ = T.load_examples(data)
    sets["template_test"] = [{"text": r["text"], "route": r["route"], "job": r["job"], "argv": r["argv"], "src": "template"}
                             for r in ex["test"]]
    return sets


def classify(model_dir: str, texts: list[str], binary: str = "obuntu-s1") -> list[dict]:
    env = {**os.environ, "OBUNTU_S1_DIR": model_dir, "OMP_NUM_THREADS": "2"}
    clean = [" ".join(t.split()) or "." for t in texts]
    p = subprocess.run(["nice", "-n", "19", binary, "serve"], input="\n".join(clean) + "\n", capture_output=True,
                       text=True, env=env, check=True)
    out = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    if len(out) != len(texts):
        raise RuntimeError(f"runner returned {len(out)} answers for {len(texts)} lines")
    return out


def ece(conf: list[float], ok: list[bool], bins: int = 10) -> float:
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            acc = sum(ok[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            tot += len(idx) / len(conf) * abs(acc - avg)
    return round(tot, 4)


def score(rows: list[dict], preds: list[dict], acts: dict[str, dict]) -> dict[str, Any]:
    n = len(rows)
    route_ok = [p["route"]["label"] == r["route"] for r, p in zip(rows, preds)]
    res: dict[str, Any] = {"rows": n, "gold_act": sum(r["route"] == "act" for r in rows),
                           "route_acc": round(sum(route_ok) / max(1, n), 4),
                           "ece_route": ece([p["route"]["p"] for p in preds], route_ok)}
    non_act = [(r, p) for r, p in zip(rows, preds) if r["route"] != "act"]
    res["job_acc_nonact"] = round(sum(p["job"]["label"] == r["job"] for r, p in non_act) / max(1, len(non_act)), 4)
    per_route = Counter(r["route"] for r in rows)
    res["per_route_acc"] = {k: round(sum(ok for r, ok in zip(rows, route_ok) if r["route"] == k) / v, 3)
                            for k, v in sorted(per_route.items())}
    confusions = Counter(f"{r['route']}->{p['route']['label']}" for r, p in zip(rows, preds)
                         if r["route"] != p["route"]["label"])
    res["top_confusions"] = dict(confusions.most_common(6))
    for g in GATES:
        fires = correct = wrong_nonact = 0
        examples = []
        for r, p in zip(rows, preds):
            intent = p["intent"]["label"]
            if p["route"]["label"] != "act" or intent not in acts or min(p["route"]["p"], p["intent"]["p"]) < g:
                continue
            argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
            if not complete:
                continue                     # runtime asks for the missing slot instead of acting
            fires += 1
            good = r["route"] == "act" and argv == r["argv"]
            correct += good
            if not good:
                wrong_nonact += r["route"] != "act"
                if len(examples) < 8:
                    examples.append(f"{r['text']!r} [{r['src']}] -> {' '.join(argv)}")
        res[f"gate_{g}"] = {"fires": fires, "act_precision": round(correct / fires, 4) if fires else None,
                            "act_recall": round(correct / max(1, res["gold_act"]), 4), "wrong_act": fires - correct,
                            "wrong_act_rate": round((fires - correct) / max(1, n), 4), "wrong_act_nonact": wrong_nonact,
                            "wrong_examples": examples}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=onnx_dir (repeatable)")
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--binary", default="obuntu-s1")
    a = ap.parse_args(argv)
    acts = {x["id"]: x for x in read_jsonl(a.data / "actions/actions.jsonl")}
    sets = load_sets(a.data, acts)
    result: dict[str, Any] = {"sets": {k: len(v) for k, v in sets.items()}, "models": {}}
    for spec in a.model:
        name, d = spec.split("=", 1)
        result["models"][name] = {"dir": d}
        for sname, rows in sets.items():
            preds = classify(d, [r["text"] for r in rows], a.binary)
            result["models"][name][sname] = score(rows, preds, acts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    for name, m in result["models"].items():
        for sname in sets:
            s = m[sname]
            g = s["gate_0.5"]
            print(f"{name:4} {sname:16} n={s['rows']:5} route={s['route_acc']:.3f} ece={s['ece_route']:.3f} "
                  f"fires@.5={g['fires']:4} prec={g['act_precision']} recall={g['act_recall']} wrong={g['wrong_act']} "
                  f"(nonact {g['wrong_act_nonact']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
