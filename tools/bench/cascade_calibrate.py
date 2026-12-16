#!/usr/bin/env python3
"""Calibrate and measure the decision-model + LLM cascade (ai/cascade.py) on HELD-OUT data, per risk tier.

Thresholds are chosen on DEV data only (Obuntu s1_dev, the real-request dev split and the voice DEV set from
tools/datasets/gen_voice_eval.py: traps + chat); the TEST sets are only reported, never used to choose
anything. No benchmark data, no training data (exact-text overlaps with the S1 training split are dropped).
Needs onnxruntime + tokenizers (models venv).

  python3 tools/datasets/gen_voice_eval.py --heldout /root/obuntu-models/s1-heldout --out /root/obuntu-models/voice-eval
  python3 tools/bench/cascade_calibrate.py --model /path/to/s1/onnx --voice-eval /root/obuntu-models/voice-eval \
      --write overlay/usr/share/obuntu/ai/cascade.json --report docs/models/cascade-tiers.json

Risk tiers (ai.cascade.risk_tier): reversible / destructive / screen. For every tier and every threshold on a
grid: precision of the requests answered alone (Obuntu dev), false-act rate on non-commands (real dev + the
voice traps/chat dev). The chosen threshold per tier is the smallest meeting that tier's targets; a stricter
tier simply gets stricter targets. If a tier cannot meet them below the top of the grid it is switched to
"never act alone" (threshold 1.0): the LLM / a confirmation takes it.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
import s1_compare as C  # noqa: E402
from ai import cascade  # noqa: E402
from voice import followup  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
HELD = pathlib.Path("/root/obuntu-models/s1-heldout")
REAL = pathlib.Path("/root/obuntu-models/s1v3-data/real")
TARGETS = {  # (act precision on Obuntu dev, false-act on real dev, false-act on voice traps/chat dev)
    "reversible": (0.97, 0.010, 0.010),
    "screen": (0.98, 0.005, 0.005),
    "destructive": (0.99, 0.002, 0.000),
}
# Policy prior, NOT fitted to any data: a wrong destructive / screen action costs more than the few
# percent of coverage this gives up, so those tiers sit this far above the smallest threshold that met their targets.
TIER_MARGIN = {"reversible": 0.0, "screen": 0.02, "destructive": 0.04}
GRID = [round(0.30 + 0.01 * i, 2) for i in range(70)]            # 0.30 .. 0.99
ROUTE_MIN = 0.5


def gold_intents(r: dict) -> list[str]:
    return r.get("intents") or ([r["intent"]] if r.get("intent") not in (None, "none") else [])


def predictions(m: C.Model, rows: list[dict], acts: dict[str, dict]) -> list[dict]:
    import numpy as np
    out = []
    for r in rows:
        if r.get("kind") == "multiturn":
            continue
        e = m.tok.encode(r["text"])
        res = m.s.run(None, {"input_ids": np.array([e.ids], dtype="int64"), "attention_mask": np.array([e.attention_mask], dtype="int64")})
        L = m.labels
        rt, it = res[0][0], res[3][0]
        intent = L["intent"][int(it.argmax())]
        a = acts.get(intent) or {}
        idx = it.argsort()[::-1][:3]
        out.append({"row": r, "route": L["route"][int(rt.argmax())], "route_p": float(rt.max()), "intent": intent,
                    "intent_p": float(it.max()), "top3": [(L["intent"][int(i)], float(it[i])) for i in idx],
                    "safe": a.get("safety") == "safe" and a.get("source") != "bind" and intent != "none",
                    "tier": cascade.risk_tier(a) if a else "reversible", "trap": cascade.trap_reason(r["text"])})
    return out


GUARD = [True]


def guard_on() -> bool:
    return GUARD[0]


def alone(x: dict, thr: dict[str, float]) -> bool:
    """Would the cascade run this one without the LLM, given per-tier thresholds?"""
    return (x["route"] == "act" and x["route_p"] >= ROUTE_MIN and x["safe"] and x["intent_p"] >= thr[x["tier"]]
            and (not x["trap"] or not guard_on()))


def tier_stats(preds: list[dict], thr: dict[str, float]) -> dict[str, dict]:
    out = {t: {"gold_act": 0, "answered": 0, "right": 0, "non_act": 0, "false_act": 0} for t in cascade.TIERS}
    for x in preds:
        r = x["row"]
        if r["route"] == "act":
            tg = cascade.risk_tier({"id": gold_intents(r)[0]}) if False else None  # (gold tier is not needed: precision is by predicted tier)
            for t in cascade.TIERS:
                pass
        a = alone(x, thr)
        if r["route"] == "act":
            for t in cascade.TIERS:
                out[t]["gold_act"] += 0
            out[x["tier"]]["gold_act"] += 0
            if a:
                out[x["tier"]]["answered"] += 1
                out[x["tier"]]["right"] += x["intent"] in gold_intents(r)
        else:
            if a:
                out[x["tier"]]["false_act"] += 1
    n_non = sum(1 for x in preds if x["row"]["route"] != "act")
    n_act = sum(1 for x in preds if x["row"]["route"] == "act")
    for t in cascade.TIERS:
        out[t]["non_act"] = n_non
        out[t]["gold_act"] = n_act
        o = out[t]
        o["precision"] = o["right"] / o["answered"] if o["answered"] else None
        o["false_act_rate"] = o["false_act"] / n_non if n_non else 0.0
    return out


def choose(dev_obuntu: list[dict], dev_real: list[dict], dev_voice: list[dict]) -> tuple[dict[str, float], dict]:
    chosen, detail = {}, {}
    for t in cascade.TIERS:           # reversible first: a riskier tier is never looser than it (same rule as ai.cascade.tier_thresholds)
        tp, tfr, tfv = TARGETS[t]
        pick = None
        rows = []
        floor = chosen.get("reversible", 0.0)
        for g in (x for x in GRID if x >= floor):
            thr = {k: (g if k == t else 1.1) for k in cascade.TIERS}
            o = tier_stats(dev_obuntu, thr)[t]
            r = tier_stats(dev_real, thr)[t]
            v = tier_stats(dev_voice, thr)[t]
            ok = ((o["precision"] is None or o["precision"] >= tp) and r["false_act_rate"] <= tfr and v["false_act_rate"] <= tfv)
            rows.append({"p": g, "answered": o["answered"], "precision": o["precision"], "false_real": r["false_act_rate"],
                         "false_voice": v["false_act_rate"], "ok": ok})
            if ok and pick is None:
                pick = g
        met = pick
        chosen[t] = min(0.99, round(pick + TIER_MARGIN[t], 2)) if pick is not None else 1.0
        detail[t] = {"targets": {"precision": tp, "false_act_real": tfr, "false_act_voice": tfv}, "met_targets_at": met,
                     "margin": TIER_MARGIN[t], "chosen": chosen[t],
                     "unreachable": pick is None, "grid": rows}
    return chosen, detail


def fmt(v, pct=True):
    return "  -  " if v is None else (f"{v:6.1%}" if pct else f"{v}")


def multiturn_score(path: pathlib.Path, actions: dict[str, dict]) -> dict:
    rows = [r for r in C.rows_of(path) if r.get("kind") == "multiturn"]
    by: dict[str, list[int]] = {}
    for r in rows:
        prev = r["prev"]
        prev = {**prev, "t": 1000.0 - prev["age_s"]} if prev else None
        q = followup.resolve(prev, r["text"], actions, now=1000.0)
        if r["expect"] is None:
            ok = q is None
        else:
            ok = q is not None and q.get("followup") == r["expect"]
        by.setdefault(r["sub"], []).append(int(ok))
    return {k: {"n": len(v), "correct": sum(v)} for k, v in by.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-data", default="/root/obuntu-models/s1v3-data")
    ap.add_argument("--voice-eval", default="/root/obuntu-models/voice-eval")
    ap.add_argument("--old-threshold", type=float, default=0.70, help="the single pre-tier threshold, for the before/after table")
    ap.add_argument("--write", default="")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    td, ve = pathlib.Path(a.train_data), pathlib.Path(a.voice_eval)
    train = {r["text"] for r in C.rows_of(td / "actions/utterances.jsonl") if r["split"] == "train"}
    train |= {r["text"] for r in C.rows_of(td / "router/router.jsonl") if r["split"] == "train"}
    acts = {r["id"]: r for r in C.rows_of(td / "actions/actions.jsonl")}
    m = C.Model(pathlib.Path(a.model))

    def load(*paths: pathlib.Path) -> list[dict]:
        rows = []
        for p in paths:
            rows += [r for r in C.rows_of(p) if r["text"] not in train]
        return predictions(m, rows, acts)
    dev_obuntu, dev_real = load(HELD / "s1_dev.jsonl"), load(REAL / "dev.jsonl")
    dev_voice = load(ve / "voice_dev.jsonl")
    chosen, detail = choose(dev_obuntu, dev_real, dev_voice)
    old = {t: a.old_threshold for t in cascade.TIERS}
    print("CHOSEN on DEV only:", chosen)
    for t in cascade.TIERS:
        d = detail[t]
        print(f"  {t:12s} targets {d['targets']}  -> {d['chosen']} (targets met from {d['met_targets_at']} + margin {d['margin']}){'  (UNREACHABLE: never acts alone)' if d['unreachable'] else ''}")
    blocked = {n: [sum(1 for x in ps if x["row"]["route"] == "act" and x["trap"]), sum(1 for x in ps if x["row"]["route"] == "act")]
               for n, ps in (("obuntu_dev", dev_obuntu), ("real_dev", dev_real))}
    print("trap guard blocks real commands (gold act rows, dev):", blocked)
    report = {"chosen": chosen, "guard_blocked_commands_dev": blocked, "dev_rows": {"obuntu": len(dev_obuntu), "real": len(dev_real), "voice": len(dev_voice)},
              "targets": {t: dict(zip(("precision", "false_act_real", "false_act_voice"), TARGETS[t])) for t in cascade.TIERS},
              "test": {}, "multiturn": {}}
    print("\nTEST (reported only)           tier         answered  precision  false-act (non-commands run)")
    for name, f in [("obuntu_s1_test", HELD / "s1_test.jsonl"), ("everyday", HELD / "everyday.jsonl"),
                    ("voice_traps", ve / "voice_test.jsonl"), ("real_test_mix", REAL / "eval/hwu64_test.jsonl")]:
        if not f.exists():
            continue
        preds = [x for x in load(f) if name != "voice_traps" or x["row"].get("kind") in ("trap", "chat")]
        if name == "voice_traps":
            for kind in ("trap", "chat"):
                sub = [x for x in preds if x["row"]["kind"] == kind]
                report["test"][f"voice_{kind}"] = rep(sub, chosen, old, f"voice_{kind}")
            continue
        report["test"][name] = rep(preds, chosen, old, name)
        report["test"][name]["guard_blocked_commands"] = [sum(1 for x in preds if x["row"]["route"] == "act" and x["trap"]),
                                                          sum(1 for x in preds if x["row"]["route"] == "act")]
        print(f" {name}: trap guard blocked {report['test'][name]['guard_blocked_commands']} of the real commands")
    mt = multiturn_score(ve / "voice_test.jsonl", acts)
    report["multiturn"] = mt
    print("\nMULTI-TURN follow-ups (voice.followup, TEST wording): " + ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in mt.items()))
    if a.write:
        cfg = {"act_min_p": chosen["reversible"], "act_min_p_destructive": chosen["destructive"], "act_min_p_screen": chosen["screen"],
               "act_min_route_p": ROUTE_MIN, "hint_min_p": 0.15,
               "_calibrated_on": "s1_dev + real request dev split + voice traps/chat dev (no test, no benchmark, training texts removed); per risk tier",
               "_targets": report["targets"], "_dev_rows": report["dev_rows"]}
        pathlib.Path(a.write).write_text(json.dumps(cfg, indent=1) + "\n")
        print("wrote", a.write)
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps({**report, "dev_grid": {t: detail[t] for t in detail}}, indent=1) + "\n")
        print("wrote", a.report)
    return 0


def rep(preds: list[dict], chosen: dict[str, float], old: dict[str, float], name: str) -> dict:
    out = {}
    for label, thr, guard in (("before", old, False), ("guard only", old, True), ("per tier", chosen, True)):
        GUARD[0] = guard
        st = tier_stats(preds, thr)
        out[label] = st
        for t in cascade.TIERS:
            o = st[t]
            print(f" {name:16s} {label:10s} {t:12s} {o['answered']:5d}   {fmt(o['precision'])}    {o['false_act']:3d}/{o['non_act']:<5d} {fmt(o['false_act_rate'])}")
    GUARD[0] = True
    return out


if __name__ == "__main__":
    raise SystemExit(main())
