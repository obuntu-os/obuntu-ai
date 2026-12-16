#!/usr/bin/env python3
"""Obuntu verifier labels (`obuntu-verifier/1`) from Gym trajectories: no LLM, no benchmark data.

    vlabels.py build --split train --out ~/obuntu-models/verifier/labels-train.jsonl
    vlabels.py build --split eval  --out ~/obuntu-models/verifier/labels-eval.jsonl   # EVAL ONLY, never trained on

Two heads (one row = one decision):
  goal_done    (goal, first view of the task, current view)  yes = final view of a checker-passed episode;
               no  = the precheck view (the checker FAILED there), earlier views of multi-step episodes, a view from a
               different task (mismatch), a different task of the same family (hard mismatch), and on eval the final
               view of attempts the checker failed.
  step_worked  (goal, first view, before, action, after)     yes = the step moved the view closer to the verified final view
               (visible progress); no = no-op (nothing changed but the clock/CPU ticks), undo (before/after swapped),
               wrong_effect (another task's change applied instead), wrong_target (another task's goal+action).
Episodes whose final view equals the precheck view on screen (settings, files, text: nothing to see) cannot be judged from
the screen by any model: they give no rows and are counted as `unobservable`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()
from computer import verifier as V  # noqa: E402
from computer import verifier_model as M  # noqa: E402

TRAJ = _paths.models_dir() / "gym/trajectories"


def flat(view):
    it = M._items(view)
    return it["w"] | {"E" + x for x in it["e"]} | {"V" + x for x in it["v"]}


def dev_family(fam: str) -> bool:
    """Family-grouped dev split of TRAIN (calibration / thresholds / model choice): ~20% of families."""
    return int(hashlib.sha1(fam.encode()).hexdigest(), 16) % 5 == 0


def delta_apply(base, other_before, other_after):
    """Apply another step's change (added / removed items) onto `base` (raw views)."""
    ob, oa = set(map(tuple, other_before["elements"])), set(map(tuple, other_after["elements"]))
    ow_b, ow_a = set(map(tuple, other_before["windows"])), set(map(tuple, other_after["windows"]))
    els = (set(map(tuple, base["elements"])) - (ob - oa)) | (oa - ob)
    wins = (set(map(tuple, base["windows"])) - (ow_b - ow_a)) | (ow_a - ow_b)
    out = dict(base)
    out["elements"], out["windows"] = sorted(els), sorted(wins)
    return out


def noop(before, after):
    """No effect: everything that is not a ticking part of the shell stays as before; the ticking parts show the later value."""
    vol = [t for t in after["elements"] if M._VOLATILE.match(str(t[1]))]
    keep = [t for t in before["elements"] if not M._VOLATILE.match(str(t[1]))]
    out = dict(before)
    out["elements"] = sorted(map(tuple, keep + vol))
    return out


def build(split: str, seed: int = 7):
    rng = random.Random(seed)
    eps = [json.loads(l) for l in open(TRAJ / f"{split}.jsonl")]
    if split == "train" and any(e.get("EVAL_ONLY") or e.get("task_split") != "train" for e in eps):
        raise SystemExit("train file contains held-out rows")
    recs = []
    for e in eps:
        st = [V._obs_view(s["obs"]) for s in e["steps"]] + [V._obs_view(e["final_obs"])]
        acts = [s["action"] for s in e["steps"]]
        oks = [bool((s.get("result") or {}).get("ok", True)) for s in e["steps"]]
        recs.append({"e": e, "states": st, "acts": acts, "oks": oks, "start": st[0], "final": st[-1],
                     "passed": bool(e["verdict"]["passed"]), "obs": flat(st[0]) != flat(st[-1])})
    by_fam: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        by_fam.setdefault(r["e"]["family"], []).append(i)
    rows, stats = [], {}

    def bump(k):
        stats[k] = stats.get(k, 0) + 1

    def row(head, kind, label, r, goal, start, before, after, action, ok):
        rows.append({"schema": V.SCHEMA, "head": head, "kind": kind, "label": label, "family": r["e"]["family"], "task": r["e"]["task"],
                     "dev": dev_family(r["e"]["family"]) if split == "train" else False, "goal": goal, "start": start, "before": before,
                     "after": after, "action": action, "ok": ok})
        bump(f"{head}/{kind}/{label}")

    def other(i, same_family=None):
        fam = recs[i]["e"]["family"]
        pool = [j for j, r in enumerate(recs) if r["obs"] and r["passed"] and ((r["e"]["family"] == fam) if same_family else (r["e"]["family"] != fam))
                and r["e"]["task"] != recs[i]["e"]["task"]]
        return rng.choice(pool) if pool else None

    for i, r in enumerate(recs):
        e, goal, st = r["e"], r["e"]["goal"], r["states"]
        last_act = r["acts"][-1] if r["acts"] else {}
        if not r["passed"]:                     # real checker-verified "not done" (eval has 5)
            row("goal_done", "checker_failed", 0, r, goal, r["start"], r["start"], r["final"], last_act, r["oks"][-1] if r["oks"] else True)
            continue
        if not r["obs"]:
            bump("unobservable_episodes")
            continue
        fin = flat(r["final"])
        row("goal_done", "final", 1, r, goal, r["start"], st[-2], r["final"], last_act, r["oks"][-1])
        row("goal_done", "precheck", 0, r, goal, r["start"], r["start"], r["start"], r["acts"][0], True)
        mids = [k for k in range(1, len(st) - 1) if flat(st[k]) != fin and flat(st[k]) != flat(r["start"])]
        for k in rng.sample(mids, min(1, len(mids))):
            row("goal_done", "intermediate", 0, r, goal, r["start"], st[k - 1], st[k], r["acts"][k - 1], r["oks"][k - 1])
        mine = fin - flat(r["start"])
        for same in (False, False, True):
            j = other(i, same)
            if j is None or (mine and mine <= flat(recs[j]["final"])):   # the other state may satisfy this goal too: skip
                continue
            o = recs[j]
            row("goal_done", "mismatch_hard" if same else "mismatch", 0, r, goal, o["start"], o["states"][-2], o["final"], o["acts"][-1], True)
        # steps
        for k in range(len(r["acts"])):
            b, a, act, ok = st[k], st[k + 1], r["acts"][k], r["oks"][k]
            if not ok or flat(b) == flat(a):
                bump("step_skipped_no_visible_change" if ok else "step_skipped_failed")
                continue
            if len(flat(a) ^ fin) >= len(flat(b) ^ fin):
                bump("step_skipped_no_progress")
                continue
            row("step_worked", "progress", 1, r, goal, r["start"], b, a, act, ok)
            row("step_worked", "noop", 0, r, goal, r["start"], b, noop(b, a), act, ok)
            row("step_worked", "undo", 0, r, goal, r["start"], a, b, act, ok)
            j = other(i)
            if j is not None:
                o = recs[j]
                ks = [q for q in range(len(o["acts"])) if flat(o["states"][q]) != flat(o["states"][q + 1])]
                if ks:
                    q = rng.choice(ks)
                    row("step_worked", "wrong_effect", 0, r, goal, r["start"], b, delta_apply(b, o["states"][q], o["states"][q + 1]), act, ok)
                row("step_worked", "wrong_target", 0, r, o["e"]["goal"], o["start"], b, a, o["acts"][0], True)
    stats["episodes"] = len(recs)
    stats["episodes_observable"] = sum(1 for r in recs if r["obs"] and r["passed"])
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, stats = build(a.split)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(stats, indent=1, sort_keys=True))
    print("rows", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
