#!/usr/bin/env python3
"""recorder: Gym runs in the VM -> trajectory data for Obuntu's own computer-use actor.

Every attempt that `gym.py run` makes (agent or oracle) becomes one EPISODE: the goal, then per step the
observation (a compact element list: the accessibility tree plus Obuntu's own UI self-description, see
gym_guest.py observe), the action and its result; then the checker's verdict. Episodes are appended to

  <root>/train.jsonl      verified successes of TRAIN families only (the checker passed)
  <root>/failures.jsonl   train-family attempts the checker failed: for analysis, never for SFT
  <root>/eval.jsonl       every attempt of a HELD-OUT family, marked EVAL_ONLY; never mixed into train
  <root>/shots/<episode>/  optional screenshots (of the throwaway VM's display only)
  <root>/README.md        the dataset card, rewritten with current counts after each run

The split is decided here and only here (`dataset_split`), and `verify` re-checks a whole directory: no
held-out family in train or failures, nothing in train that the checker did not pass, no family in both
train/failures and eval. Rows that test nothing (skipped, setup failed, discarded because the check already
passed) are not recorded. Records hold no host paths and no host data: everything comes from the VM.
"""
from __future__ import annotations

import json
import pathlib
import re
import time
from collections import defaultdict
from typing import Any, Iterable

SCHEMA = "obuntu-gym-traj/1"
SPLITS = ("train", "failures", "eval")
DEFAULT_ROOT = pathlib.Path.home() / "obuntu-models" / "gym" / "trajectories"
RECORDED_STATUSES = ("success", "fail")   # only attempts the checker actually judged
OUTPUT_TAIL = 600                         # chars of a step's output kept in its result


def dataset_split(task_split: str, status: str) -> str | None:
    """The ONE place the split is decided. Held-out families -> eval (whatever the outcome); train
    families -> train only when the checker passed, failures otherwise; anything unjudged -> None."""
    if status not in RECORDED_STATUSES:
        return None
    if task_split == "heldout":
        return "eval"
    if task_split != "train":
        return None
    return "train" if status == "success" else "failures"


def oracle_steps(cmds: Iterable[str], results: Iterable[tuple[int, str]],
                 observations: Iterable[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Scripted-solution steps: each a shell/API command (the oracle acts through the Agent API, the mock
    suite's HTTP or a shell; it is labelled so a trainer can keep or drop such actions)."""
    steps = []
    for n, (cmd, (rc, out), obs) in enumerate(zip(cmds, results, observations), 1):
        steps.append({"n": n, "obs": obs, "action": {"type": "shell", "cmd": cmd},
                      "result": {"ok": rc == 0, "rc": rc, "output": (out or "")[-OUTPUT_TAIL:]}})
    return steps


def pilot_steps(lines: Iterable[dict[str, Any]], first_obs: dict[str, Any] | None) -> list[dict[str, Any]]:
    """An agent run's Pilot step log (obuntu-computer tasks/<id>/steps.jsonl) -> recorder steps. A Pilot line
    that carries its own observation ("obs") keeps it; otherwise only the first step gets the observation the
    Gym took right before the agent started (the Gym cannot look between the agent's own steps)."""
    steps = []
    for i, ln in enumerate(lines):
        obs = ln.get("obs") if isinstance(ln.get("obs"), dict) else (first_obs if i == 0 else None)
        steps.append({"n": int(ln.get("n") or i + 1), "obs": obs,
                      "action": {"type": str(ln.get("kind") or "step"), "caption": str(ln.get("caption", ""))[:120],
                                 "target": str(ln.get("target", ""))[:60]},
                      "result": {"ok": bool(ln.get("ok")), "detail": str(ln.get("detail", ""))[:240]}})
    return steps


_HOST_PATH = re.compile(r"/home/[^/\s\"']+")


def scrub(v: Any) -> Any:
    """No host home paths in a record (a guest path names only the VM's made-up demo user, but a host
    one would name the person running the Gym)."""
    if isinstance(v, str):
        return _HOST_PATH.sub("~", v) if not v.startswith("/home/demo") else v
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    return v


def episode(row: dict[str, Any], task: dict[str, Any], *, run_id: str, source: str,
            steps: list[dict[str, Any]], final_obs: dict[str, Any] | None) -> dict[str, Any] | None:
    """One gym result row (+ its steps) -> an episode record, or None when the row is not recorded."""
    split = dataset_split(task["split"], row.get("status", ""))
    if split is None:
        return None
    chk = row.get("check") or {}
    rec = {
        "schema": SCHEMA, "id": f"{run_id}/{task['id']}/{row.get('attempt', 0)}", "run": run_id,
        "source": source, "dataset_split": split, "task": task["id"], "family": task["family"],
        "task_split": task["split"], "task_sha": row.get("task_sha", ""), "tags": task.get("tags", []),
        "difficulty": task.get("difficulty"), "goal": row.get("goal", ""), "goal_index": row.get("goal_index", 0),
        "attempt": row.get("attempt", 0), "steps": steps, "final_obs": final_obs,
        "verdict": {"passed": bool(chk.get("passed")), "score": chk.get("score", 0.0),
                    "detail": str(chk.get("detail", ""))[:300]},
        "precheck_passed": bool((row.get("precheck") or {}).get("passed")),
        "time_s": row.get("time_s"), "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if row.get("perturb"):
        rec["perturb"] = row["perturb"]   # screen size / theme / distractor windows applied before setup
    if split == "eval":
        rec["EVAL_ONLY"] = True
    return scrub(rec)


class Recorder:
    """Appends episodes to <root>/{train,failures,eval}.jsonl. Re-recording the same episode id is a no-op."""

    def __init__(self, root: pathlib.Path = DEFAULT_ROOT) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.seen: set[str] = set()
        self.heldout_families: set[str] = set()
        for s in SPLITS:
            for r in read_split(self.root, s):
                self.seen.add(r.get("id", ""))
                if s == "eval":
                    self.heldout_families.add(r.get("family", ""))
        self.counts: dict[str, int] = defaultdict(int)

    def write(self, rec: dict[str, Any] | None) -> str | None:
        if rec is None or rec["id"] in self.seen:
            return None
        split = rec["dataset_split"]
        # belt and braces: the split rules, re-checked at the point of writing
        if rec["task_split"] == "heldout" and split != "eval":
            raise ValueError(f"{rec['id']}: a held-out family may only go to eval")
        if split == "eval" and not rec.get("EVAL_ONLY"):
            raise ValueError(f"{rec['id']}: eval episodes must be marked EVAL_ONLY")
        if split == "train" and not rec["verdict"]["passed"]:
            raise ValueError(f"{rec['id']}: only verified successes go to train")
        if split != "eval" and rec["family"] in self.heldout_families:
            raise ValueError(f"{rec['id']}: family {rec['family']} is held out (already in eval)")
        with (self.root / f"{split}.jsonl").open("a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.seen.add(rec["id"])
        if split == "eval":
            self.heldout_families.add(rec["family"])
        self.counts[split] += 1
        return split

    def finish(self) -> dict[str, Any]:
        stats = summarize(self.root)
        (self.root / "README.md").write_text(dataset_card(stats))
        return stats


def read_split(root: pathlib.Path, split: str) -> list[dict[str, Any]]:
    p = pathlib.Path(root) / f"{split}.jsonl"
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def recorded_tasks(roots: Iterable[pathlib.Path]) -> set[str]:
    """Task ids that already have an episode (any split) in any of these directories."""
    return {r.get("task", "") for d in roots for s in SPLITS for r in read_split(d, s)}


def content_key(r: dict[str, Any]) -> str:
    """Two episodes are duplicates when the same task, goal wording and screen/theme/distractor variant produced
    the same actions: re-running the same thing adds nothing. The run id and timing are not part of it."""
    acts = json.dumps([st.get("action") for st in r.get("steps", [])], sort_keys=True)
    return json.dumps([r.get("task_sha") or r.get("task"), r.get("goal"), r.get("perturb") or {}, acts], sort_keys=True)


def _write_split(root: pathlib.Path, split: str, rows: list[dict[str, Any]]) -> None:
    (root / f"{split}.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


def dedupe(root: pathlib.Path) -> dict[str, int]:
    """Drop repeated ids and repeated content (content_key) inside one directory, per split, keeping the first."""
    root = pathlib.Path(root)
    removed: dict[str, int] = {}
    seen: set[str] = set()
    ids: set[str] = set()
    for s in SPLITS:
        rows, keep = read_split(root, s), []
        for r in rows:
            k = content_key(r)
            if r.get("id") in ids or k in seen:
                continue
            ids.add(r.get("id", ""))
            seen.add(k)
            keep.append(r)
        removed[s] = len(rows) - len(keep)
        if removed[s]:
            _write_split(root, s, keep)
    (root / "README.md").write_text(dataset_card(summarize(root)))
    return removed


def merge(into: pathlib.Path, srcs: list[pathlib.Path]) -> dict[str, int]:
    """Append every source directory's episodes (screenshots too) to `into` through the Recorder's split rules,
    skipping repeated ids and repeated content. Returns episodes added per split and duplicates dropped."""
    rec = Recorder(into)
    keys = {content_key(r) for s in SPLITS for r in read_split(into, s)}
    added: dict[str, int] = defaultdict(int)
    dups = 0
    for d in srcs:
        for s in SPLITS:
            for r in read_split(d, s):
                k = content_key(r)
                if k in keys or r.get("id") in rec.seen:
                    dups += 1
                    continue
                if rec.write(r):
                    keys.add(k)
                    added[s] += 1
        shots = pathlib.Path(d) / "shots"
        if shots.is_dir():
            import shutil
            shutil.copytree(shots, pathlib.Path(into) / "shots", dirs_exist_ok=True)
    rec.finish()
    return {**added, "duplicates": dups}


def verify(root: pathlib.Path) -> list[str]:
    """Problems with a trajectory directory's split rules ([] when it is clean)."""
    probs: list[str] = []
    fams: dict[str, set[str]] = defaultdict(set)
    for s in SPLITS:
        for r in read_split(root, s):
            fams[s].add(r.get("family", ""))
            if r.get("schema") != SCHEMA:
                probs.append(f"{s}: {r.get('id')}: schema {r.get('schema')!r}")
            if r.get("dataset_split") != s:
                probs.append(f"{s}: {r.get('id')}: says dataset_split={r.get('dataset_split')!r}")
            if s != "eval" and r.get("task_split") == "heldout":
                probs.append(f"{s}: {r.get('id')}: held-out family {r.get('family')} outside eval")
            if s == "eval" and not r.get("EVAL_ONLY"):
                probs.append(f"eval: {r.get('id')}: not marked EVAL_ONLY")
            if s == "train" and not (r.get("verdict") or {}).get("passed"):
                probs.append(f"train: {r.get('id')}: the checker did not pass")
            if _HOST_PATH.search(json.dumps(r).replace("/home/demo", "")):
                probs.append(f"{s}: {r.get('id')}: contains a host home path")
    for fam in sorted((fams["train"] | fams["failures"]) & fams["eval"]):
        probs.append(f"family {fam} is in eval and in train/failures")
    return probs


def summarize(root: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {"splits": {}, "families": {}}
    fam: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for s in SPLITS:
        rows = read_split(root, s)
        out["splits"][s] = {"episodes": len(rows), "steps": sum(len(r.get("steps", [])) for r in rows),
                            "with_elements": sum(1 for r in rows if any((st.get("obs") or {}).get("elements")
                                                                       for st in r.get("steps", []))),
                            "perturbed": sum(1 for r in rows if r.get("perturb")),
                            "by_source": dict(sorted(_count(r.get("source", "?") for r in rows).items()))}
        for r in rows:
            fam[r.get("family", "?")][s] += 1
    out["families"] = {k: dict(v) for k, v in sorted(fam.items())}
    return out


def _count(xs: Iterable[str]) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for x in xs:
        c[x] += 1
    return c


def dataset_card(stats: dict[str, Any]) -> str:
    sp = stats["splits"]
    rows = "\n".join(f"| `{s}` | {sp[s]['episodes']} | {sp[s]['steps']} | {sp[s]['with_elements']} | {sp[s]['perturbed']} | "
                     f"{', '.join(f'{k} {v}' for k, v in sp[s]['by_source'].items()) or '-'} |" for s in SPLITS)
    return f"""# Obuntu Gym trajectories

Training and evaluation data for Obuntu's own computer-use actor, recorded by the Obuntu Gym
(`tools/gym/recorder.py`, schema `{SCHEMA}`). Updated {time.strftime("%Y-%m-%d %H:%M")}.

| split | episodes | steps | episodes with element lists | with a layout variant | by source |
|---|---|---|---|---|---|
{rows}

## Splits (by family, enforced by `recorder.verify`)

* **train**: attempts on TRAIN families that the task's deterministic checker passed. Nothing else.
* **failures**: attempts on train families that the checker failed. Kept for analysis (error taxonomy,
  preference pairs against a success on the same task); not for supervised fine-tuning.
* **eval**: every attempt on a HELD-OUT family, successful or not. Every record has `"EVAL_ONLY": true`.
  Never train on these; no held-out family may appear in train or failures.

`source` says who acted: `oracle` (the task's scripted solution: shell, Agent API or the mock suite's HTTP,
written to prove the checker) or `agent` (a model run through `--agent`, e.g. the Pilot). Oracle episodes
show solved end states and API-level actions; GUI-level actions come from agent runs.

## Schema

One JSON object per line: `id` (`run/task/attempt`), `run`, `source`, `dataset_split`, `task`, `family`,
`task_split`, `task_sha`, `tags`, `difficulty`, `goal`, `goal_index`, `attempt`, `steps`, `final_obs`,
`verdict` (`passed`, `score`, `detail`), `precheck_passed` (always false: the check failed before the attempt),
`time_s`, `recorded`, `perturb` (when the run used `--perturb`: screen `mode`/`scale`, colour `theme`, `windows` =
titles of distractor terminals, applied before setup; the checkers never read these) and `EVAL_ONLY` on eval rows. Each step: `n`, `obs`, `action`, `result`.

An observation (`obs`) is `active` (class, title, rect), `windows` (class, title), `elements` (at most 80:
`id`, `role`, `name`, `value`, `source`, `focused`, `checked`, `editable`, `rect` as `[x, y, w, h]`), `tiers`
(`hyprland`, `atspi`, `obuntu-ui` ...) and, when the run used `--record-shots`, `screenshot`: a file name under
`shots/<run>/<task>/<attempt>/`. Element lists come from `computer/perception.py` (the accessibility tree and
`qs ipc call ui describe`, the Quickshell UI's own description), PII-redacted. Agent runs carry the Pilot's
step log as actions; the Gym observes before the first step and after the last, and a step keeps a
per-step observation only when the agent logged one.

Some episodes have no element list: the observation fell back to the Hyprland window list when the shell's
accessibility/ipc layer answered late under host load (`with_elements` counts the rest; filter on it for
perception training). Later runs retry an empty observation. Duplicates (same task, goal wording, layout variant
and actions) are dropped by `gym.py record-dedupe`.

## Provenance

* Recorded only inside throwaway Obuntu VMs (`tools/vm/obuntu_vm.py` clones, no host display, GPU or USB).
  No data from a real desktop, and screenshots, when taken, show only the VM's own display.
* Every file, message, contact, product and post is made up (`tools/gym/mockweb`, `gen_tasks.py`); the
  VM's user is a generated demo account. No personal data.
* Tasks are Obuntu's own (`tools/gym/tasks`, `gen_tasks.py`). No benchmark tasks or their content
  (OSWorld, WebArena and the like). Real websites appear only in read-only lookup tasks.
* Every label is a deterministic checker's verdict, never a model's opinion of itself.

## Licence

MIT, like the Obuntu repository (`LICENSE`). The recorded content is synthetic; screenshots show
Obuntu and the free software in its image under those programs' own licences.

## Families

| family | train | failures | eval |
|---|---|---|---|
""" + "\n".join(f"| `{k}` | {v.get('train', 0)} | {v.get('failures', 0)} | {v.get('eval', 0)} |"
                 for k, v in stats["families"].items()) + "\n"
