#!/usr/bin/env python3
"""Per-click and per-app-type numbers for Gym runs of Pilot, and paired A/B between two runs.

Pilot (obuntu computer/click_ground.py) writes `clicks.jsonl` next to `steps.jsonl` in its task folder: one row
per pointer click (the model's point, where Pilot really clicked and why, the element under the point, the nearest
element and its distance) and one check row per click once the next screen is in (worked / no_effect / error /
unknown, and a cause). `gym.py run` pulls that folder into `trajectories/<task>/<attempt>/pilot/`.

    python3 tools/gym/clicks.py report RUN_DIR [--json]
    python3 tools/gym/clicks.py compare BASE_RUN CAND_RUN [--json]     # paired by (task, attempt), exact McNemar
    python3 tools/gym/clicks.py failures RUN_DIR                       # every failed click with its cause

App type comes from the task's tags: pixel (canvas apps: no tree names the controls), browser (web, games, internet),
toolkit (everything else: GTK/Qt apps and Obuntu's own UI); a click counts under its task's type. Pilot also logs its
own view per click (`app`: what the tree exposed at that moment), kept in the failure listing.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import statistics
import sys
from typing import Any


def mcnemar_exact(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


JUDGED = ("success", "fail")


def load_run(run: pathlib.Path) -> list[dict[str, Any]]:
    """results.jsonl rows that a checker judged, each with its merged clicks under `_clicks`."""
    rows = [r for r in _jsonl(run / "results.jsonl") if r.get("status") in JUDGED]
    for r in rows:
        traj = pathlib.Path(r.get("trajectory") or "")
        if not traj.is_absolute():
            traj = run / traj
        r["_clicks"] = merge_clicks(_jsonl(traj / "pilot" / "clicks.jsonl"))
        r["_timing"] = _jsonl(traj / "pilot" / "timing.jsonl")
    return rows


def _med(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 1) if xs else None


def speed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Where the time goes: per model turn (Pilot's timing.jsonl) and per task, plus seconds per solved task."""
    turns = [t for r in rows for t in r.get("_timing") or []]
    secs = [float((r.get("agent") or {}).get("seconds") or 0) for r in rows]
    ok = sum(1 for r in rows if r.get("success"))
    out: dict[str, Any] = {"turns": len(turns)}
    for k in ("observe_ms", "think_ms", "act_ms"):
        out[k + "_median"] = _med([float(t[k]) for t in turns if isinstance(t.get(k), (int, float))])
    tot = sum(float(t.get("observe_ms") or 0) + float(t.get("think_ms") or 0) + float(t.get("act_ms") or 0) for t in turns)
    out["think_share"] = round(sum(float(t.get("think_ms") or 0) for t in turns) / tot, 3) if tot else None
    tout = [(float(t["tok_out"]), float(t["think_ms"])) for t in turns if t.get("tok_out") and t.get("think_ms")]
    out["out_tok_per_s"] = round(sum(a for a, _ in tout) / (sum(b for _, b in tout) / 1000), 1) if tout else None
    out["image_turn_share"] = round(sum(1 for t in turns if t.get("image")) / len(turns), 3) if turns else None
    out["seconds_per_solved_task"] = round(sum(secs) / ok, 1) if ok else None
    out["solved_seconds_median"] = _med([float((r.get("agent") or {}).get("seconds") or 0) for r in rows if r.get("success")])
    out["handed_off"] = sum(1 for r in rows if (r.get("agent") or {}).get("handed_off"))
    out["timed_out"] = sum(1 for r in rows if (r.get("agent") or {}).get("timed_out"))
    return out


def ending(r: dict[str, Any]) -> str:
    """How a run ended: passed, false_done (the agent said it finished but the check failed),
    handed_off (Pilot gave the task to a person), or other (gave up, error, timeout)."""
    a = r.get("agent") or {}
    if r.get("success"):
        return "passed"
    if a.get("claimed_ok"):
        return "false_done"
    if a.get("handed_off"):
        return "handed_off"
    return "other"


def merge_clicks(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Click rows (have 'how') with their later check row (has 'check') folded in by step number."""
    clicks: list[dict[str, Any]] = []
    by_n: dict[int, dict[str, Any]] = {}
    for ln in lines:
        if "how" in ln:
            c = dict(ln)
            clicks.append(c)
            by_n[int(ln.get("n", -1))] = c
        elif "check" in ln:
            c = by_n.get(int(ln.get("n", -1)))
            if c is not None and "check" not in c:
                c.update({k: v for k, v in ln.items() if k != "n"})
    for c in clicks:
        if "check" not in c:   # the task ended (done / step limit) before another screen was judged
            c["check"], c["cause"] = ("error", "actuator") if not c.get("ok") else ("unjudged", "")
    return clicks


def click_ok(c: dict[str, Any]) -> bool:
    return c.get("check") == "worked" and c.get("cause") != "wrong_effect"


def failure_cause(c: dict[str, Any]) -> str:
    if click_ok(c):
        return ""
    if c.get("check") == "worked":
        return "wrong_effect"
    if c.get("check") == "error":
        return "actuator_error"
    if c.get("check") == "unknown":
        return "cannot_tell"
    if c.get("check") == "unjudged":
        return "unjudged"
    # no visible effect: was the point on anything at all?
    if c.get("hit") is None and c.get("to") is None:
        d = c.get("nearest_px")
        if d is None or d < 0:
            return "no_change_nothing_near"
        return "no_change_off_element_<=30px" if d <= 30 else "no_change_off_element_>30px"
    return "no_change_on_element"


def task_app(r: dict[str, Any]) -> str:
    """The task's app type from its tags (pixel > browser > toolkit); without tags, what most of its clicks saw."""
    tags = set(r.get("tags") or [])
    if "pixel" in tags:
        return "pixel"
    if tags & {"web", "games", "internet"}:
        return "browser"
    if tags:
        return "toolkit"
    apps = [c.get("app") or "?" for c in r["_clicks"]]
    return collections.Counter(apps).most_common(1)[0][0] if apps else "none"


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"n": n, "k": k, "pct": round(100.0 * k / n, 1) if n else None}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for r in rows:
        for c in r["_clicks"]:
            c["_task_app"] = task_app(r)
    clicks = [c for r in rows for c in r["_clicks"]]
    judged = [c for c in clicks if c.get("check") in ("worked", "no_effect", "error")]
    by_app: dict[str, Any] = {}
    for app in sorted({task_app(r) for r in rows}):
        trs = [r for r in rows if task_app(r) == app]
        cls = [c for c in judged if c["_task_app"] == app]
        by_app[app] = {"tasks": _rate(sum(1 for r in trs if r.get("success")), len(trs)),
                       "clicks": _rate(sum(1 for c in cls if click_ok(c)), len(cls))}
    causes = collections.Counter(failure_cause(c) for c in clicks if not click_ok(c))
    hows = collections.Counter(c.get("how") for c in clicks)
    secs = [float((r.get("agent") or {}).get("seconds") or 0) for r in rows]
    steps = [int(r["steps"]) for r in rows if isinstance(r.get("steps"), int)]
    ms = [float(c.get("ms") or 0) for c in clicks]
    return {
        "tasks": _rate(sum(1 for r in rows if r.get("success")), len(rows)),
        "reward_mean": round(statistics.mean(float(r.get("reward") or 0) for r in rows), 3) if rows else None,
        "clicks": _rate(sum(1 for c in judged if click_ok(c)), len(judged)),
        "clicks_total": len(clicks), "clicks_unjudged": sum(1 for c in clicks if c.get("check") in ("unjudged", "unknown")),
        "by_app": by_app, "failure_causes": dict(causes.most_common()), "click_route": dict(hows.most_common()),
        "retries": sum(1 for c in clicks if c.get("retry_of") is not None),
        "agent_seconds_median": round(statistics.median(secs), 1) if secs else None,
        "agent_seconds_mean": round(statistics.mean(secs), 1) if secs else None,
        "steps_mean": round(statistics.mean(steps), 2) if steps else None,
        "click_exec_ms_median": round(statistics.median(ms), 1) if ms else None,
        "speed": speed(rows),
        "endings": dict(collections.Counter(ending(r) for r in rows).most_common()),
        "false_done": sum(1 for r in rows if ending(r) == "false_done"),
        "collateral": sum(1 for r in rows if "[guard] FAIL" in str((r.get("check") or {}).get("detail") or "")),
    }


def compare(base: list[dict[str, Any]], cand: list[dict[str, Any]]) -> dict[str, Any]:
    key = lambda r: (r.get("task"), int(r.get("attempt") or 0))  # noqa: E731
    bm, cm = {key(r): r for r in base}, {key(r): r for r in cand}
    keys = sorted(set(bm) & set(cm), key=str)
    wins = [k for k in keys if cm[k].get("success") and not bm[k].get("success")]
    losses = [k for k in keys if bm[k].get("success") and not cm[k].get("success")]
    n = len(keys)
    out = {"n": n, "base_pct": round(100.0 * sum(1 for k in keys if bm[k].get("success")) / n, 1) if n else None,
           "cand_pct": round(100.0 * sum(1 for k in keys if cm[k].get("success")) / n, 1) if n else None,
           "wins": len(wins), "losses": len(losses), "p_value": round(mcnemar_exact(len(wins), len(losses)), 4),
           "win_tasks": [k[0] for k in wins], "loss_tasks": [k[0] for k in losses]}
    sb, sc = summarize([bm[k] for k in keys]), summarize([cm[k] for k in keys])
    out["base"], out["cand"] = sb, sc
    out["by_app"] = {}
    for app in sorted(set(sb["by_app"]) | set(sc["by_app"])):
        ks = [k for k in keys if task_app(bm[k]) == app or task_app(cm[k]) == app]
        w = sum(1 for k in ks if k in wins)
        lo = sum(1 for k in ks if k in losses)
        out["by_app"][app] = {"n": len(ks), "wins": w, "losses": lo, "p_value": round(mcnemar_exact(w, lo), 4)}
    out["no_significant_regression"] = not (len(losses) > len(wins) and out["p_value"] < 0.05)
    # A false "done" is worse for a person than a handoff: report it paired, beside task success.
    fd_new = sum(1 for k in keys if ending(cm[k]) == "false_done" and ending(bm[k]) != "false_done")
    fd_gone = sum(1 for k in keys if ending(bm[k]) == "false_done" and ending(cm[k]) != "false_done")
    out["false_done"] = {"base": sb["false_done"], "cand": sc["false_done"], "new": fd_new, "gone": fd_gone,
                         "p_value": round(mcnemar_exact(fd_gone, fd_new), 4)}
    return out


def _fmt_rate(d: dict[str, Any]) -> str:
    return f"{d['pct']}% ({d['k']}/{d['n']})" if d["n"] else "n/a (0)"


def print_summary(s: dict[str, Any], title: str = "") -> None:
    if title:
        print(f"== {title}")
    print(f"tasks   {_fmt_rate(s['tasks'])}   mean reward {s['reward_mean']}")
    print(f"clicks  {_fmt_rate(s['clicks'])}   judged of {s['clicks_total']} ({s['clicks_unjudged']} unjudged/unknown)"
          f"   retries {s['retries']}")
    for app, d in s["by_app"].items():
        print(f"  {app:8s} tasks {_fmt_rate(d['tasks']):18s} clicks {_fmt_rate(d['clicks'])}")
    print(f"click route  {s['click_route']}")
    print(f"failed-click causes  {s['failure_causes']}")
    print(f"agent seconds median {s['agent_seconds_median']} mean {s['agent_seconds_mean']}   steps mean {s['steps_mean']}"
          f"   click exec ms median {s['click_exec_ms_median']}")
    print(f"endings  {s['endings']}   false done {s['false_done']}   collateral (guard failed) {s['collateral']}")
    sp = s["speed"]
    print(f"speed  {sp['seconds_per_solved_task']} s per solved task (solved median {sp['solved_seconds_median']} s)   "
          f"turn medians ms: observe {sp['observe_ms_median']} think {sp['think_ms_median']} act {sp['act_ms_median']}   "
          f"think share {sp['think_share']}   out tok/s {sp['out_tok_per_s']}   image turns {sp['image_turn_share']}   "
          f"handed off {sp['handed_off']}  timed out {sp['timed_out']}  (turns {sp['turns']})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("run", type=pathlib.Path)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("base", type=pathlib.Path)
    p.add_argument("cand", type=pathlib.Path)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("failures")
    p.add_argument("run", type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        s = summarize(load_run(a.run))
        print(json.dumps(s, indent=1)) if a.json else print_summary(s, str(a.run))
    elif a.cmd == "compare":
        r = compare(load_run(a.base), load_run(a.cand))
        if a.json:
            print(json.dumps(r, indent=1))
        else:
            print(f"paired n={r['n']}  base {r['base_pct']}%  cand {r['cand_pct']}%  wins {r['wins']} / losses {r['losses']}"
                  f"  McNemar p={r['p_value']}  {'no significant regression' if r['no_significant_regression'] else 'SIGNIFICANT REGRESSION'}")
            for app, d in r["by_app"].items():
                print(f"  {app:8s} n={d['n']} wins {d['wins']} losses {d['losses']} p={d['p_value']}")
            fd = r["false_done"]
            print(f"false done  base {fd['base']}  cand {fd['cand']}  (new {fd['new']}, gone {fd['gone']}, McNemar p={fd['p_value']})")
            print_summary(r["base"], "base")
            print_summary(r["cand"], "cand")
    else:
        for r in load_run(a.run):
            for c in r["_clicks"]:
                cause = failure_cause(c)
                if cause:
                    print(json.dumps({"task": r.get("task"), "attempt": r.get("attempt"), "app": c.get("app"),
                                      "cause": cause, "how": c.get("how"), "say": c.get("say"), "model": c.get("model"),
                                      "click": c.get("click"), "hit": c.get("hit"), "nearest": c.get("nearest"),
                                      "nearest_px": c.get("nearest_px"), "detail": c.get("detail"),
                                      "check": c.get("check")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
