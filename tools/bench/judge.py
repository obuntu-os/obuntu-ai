#!/usr/bin/env python3
"""LLM judge for computer-use trajectories through the Claude subscription (`claude -p`), EVAL_ONLY.

    python3 tools/bench/judge.py one traj.json            # {"task", "actions": [...], "screenshots": [paths]}
    python3 tools/bench/judge.py many trajs.jsonl -o verdicts.jsonl

Benchmarks that grade with an LLM (Online-Mind2Web, WebVoyager, the answer checks in WebArena-Verified and others) use
Claude Sonnet 5.6 (`claude-sonnet-5-6`) as the judge, by the owner's choice, billed to the Claude subscription instead of
an API key. Each call runs `claude -p` in a fresh empty folder with only the Read tool, so it sees the screenshots and
nothing else from this machine. `--bare` is not used: it skips the subscription sign-in.

The verdict is binary (success / failure) with a short reason, from the task, the agent's action list and up to
`--max-shots` screenshots (the last ones; the count kept is recorded, never dropped silently). One retry when the CLI
errors or returns no structured output. Each row records the model, seconds and the CLI's list-price cost
(`total_cost_usd`; on the subscription that is an equivalent, not a charge) so cost per task can be reported.

EVAL_ONLY: verdicts and trajectories never become training data, and nothing here may run on Kaggle.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

MODEL = "claude-sonnet-5-6"
SCHEMA = {
    "type": "object",
    "properties": {
        "key_points": {"type": "array", "items": {"type": "string"},
                       "description": "What the task requires, one item per requirement"},
        "verdict": {"type": "string", "enum": ["success", "failure"]},
        "reason": {"type": "string"},
    },
    "required": ["key_points", "verdict", "reason"],
    "additionalProperties": False,
}

PROMPT = """You are grading whether a computer-use agent completed a task. Grade only what the evidence shows.

Task given to the agent:
{task}

The agent's actions, in order:
{actions}

Screenshots, oldest first ({n_shots} of {n_total}; the last one is the final screen). Read each file with the Read tool:
{shots}

How to grade:
1. List the task's requirements as key points (every item, filter, quantity, date and destination it names).
2. Success only if the screenshots or the agent's final answer show every key point met. Typing a value is not the
   same as submitting it; reaching the right page is not the same as finishing the action on it.
3. Failure if any key point is unmet, unverifiable from the evidence, or contradicted, or if the agent did something
   the task did not ask for that changes data (a wrong item deleted, bought or sent).
4. The agent's own claim of success is not evidence.
{answer}
Answer with the schema: key_points, verdict (success or failure), and a one or two sentence reason."""


def build_prompt(task: str, actions: list[str], shots: list[str], n_total: int, answer: str = "") -> str:
    acts = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(actions)) or "(none recorded)"
    sh = "\n".join(shots) or "(none)"
    ans = f"\nThe agent's final answer: {answer}\n" if answer else ""
    return PROMPT.format(task=task, actions=acts, n_shots=len(shots), n_total=n_total, shots=sh, answer=ans)


def judge(traj: dict[str, Any], *, model: str = MODEL, max_shots: int = 8, claude: str | None = None,
          timeout: float = 600.0) -> dict[str, Any]:
    """One verdict. traj: {"task", "actions": [str], "screenshots": [path], "answer"?: str, "id"?: str}."""
    claude = claude or os.environ.get("OBUNTU_JUDGE_CLAUDE") or "claude"
    all_shots = [str(pathlib.Path(p).resolve()) for p in traj.get("screenshots") or [] if pathlib.Path(p).is_file()]
    kept = all_shots[-max_shots:] if max_shots > 0 else []
    out: dict[str, Any] = {"id": traj.get("id"), "model": model, "shots_used": len(kept), "shots_total": len(all_shots)}
    with tempfile.TemporaryDirectory(prefix="obuntu-judge-") as tmp:
        # Copies in an empty folder: the judge can Read these and nothing of this machine's projects.
        local = []
        for i, p in enumerate(kept):
            dst = pathlib.Path(tmp) / f"shot{i + 1:02d}{pathlib.Path(p).suffix or '.png'}"
            shutil.copyfile(p, dst)
            local.append(str(dst))
        prompt = build_prompt(str(traj.get("task") or ""), [str(a) for a in traj.get("actions") or []], local,
                              len(all_shots), str(traj.get("answer") or ""))
        cmd = [claude, "-p", "--model", model, "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
               "--tools", "Read", "--allowedTools", "Read", "--no-session-persistence", prompt]
        t0 = time.monotonic()
        last_err = ""
        for attempt in range(2):
            try:
                r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout,
                                   stdin=subprocess.DEVNULL)
                d = json.loads(r.stdout or "{}")
            except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                continue
            so = d.get("structured_output")
            if not d.get("is_error") and isinstance(so, dict) and so.get("verdict") in ("success", "failure"):
                out.update(verdict=so["verdict"], reason=str(so.get("reason") or ""),
                           key_points=list(so.get("key_points") or []),
                           cost_usd=round(float(d.get("total_cost_usd") or 0.0), 5), attempts=attempt + 1)
                break
            last_err = str(d.get("result") or r.stderr or "no structured output")[:300]
        else:
            out.update(verdict=None, error=last_err, attempts=2)
        out["seconds"] = round(time.monotonic() - t0, 1)
    return out


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    judged = [r for r in rows if r.get("verdict")]
    ok = sum(1 for r in judged if r["verdict"] == "success")
    return {"n": len(rows), "judged": len(judged), "errors": len(rows) - len(judged), "success": ok,
            "success_pct": round(100.0 * ok / len(judged), 1) if judged else None,
            "cost_usd_total": round(sum(float(r.get("cost_usd") or 0) for r in judged), 4),
            "seconds_total": round(sum(float(r.get("seconds") or 0) for r in rows), 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-shots", type=int, default=8)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("one")
    p.add_argument("traj", type=pathlib.Path)
    p = sub.add_parser("many")
    p.add_argument("trajs", type=pathlib.Path, help="JSONL, one trajectory per line")
    p.add_argument("-o", "--out", type=pathlib.Path, required=True, help="JSONL verdicts; rows already there are kept")
    a = ap.parse_args(argv)
    if a.cmd == "one":
        print(json.dumps(judge(json.loads(a.traj.read_text()), model=a.model, max_shots=a.max_shots), indent=1))
        return 0
    done = {}
    if a.out.is_file():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            if r.get("verdict"):
                done[r.get("id")] = r
    rows = list(done.values())
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        for line in a.trajs.read_text().splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("id") in done:
                continue
            r = judge(t, model=a.model, max_shots=a.max_shots)
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r.get('id')}: {r.get('verdict')} ({r.get('seconds')} s)", flush=True)
    print(json.dumps(summary(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
