#!/usr/bin/env python3
"""Turn Gym train oracles and successful train runs into Actor Lite labels.

Held-out families and EVAL_ONLY paths are refused. Oracle shell steps become
OS-level actions where a mapping exists. Successful Pilot steps become the
action that actually worked.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
from decontam import is_eval_path  # noqa: E402

SYSTEM = (
    "You are Obuntu Actor Lite, the local on-device model. Prefer OS actions: "
    "set, open_app, open_url, and file commands. Click only when the OS cannot "
    "do the job. Reply with one JSON object."
)


def _j(**kw: Any) -> str:
    return json.dumps(kw, ensure_ascii=False, separators=(",", ":"))


def map_oracle_cmd(cmd: str) -> dict[str, Any] | None:
    c = cmd.strip()
    m = re.match(r"obuntu-do\s+(\S+)\s+(\S+)", c)
    if m:
        return {"action": "set", "capability": m.group(1), "value": m.group(2)}
    m = re.match(r"obuntu-theme-set\s+(\S+)", c)
    if m:
        return {"action": "set", "capability": "appearance.theme", "value": m.group(1)}
    m = re.match(r"\$GYMCTL open-url\s+'?(\S+?)'?\s*$", c)
    if m:
        return {"action": "open_url", "text": m.group(1)}
    m = re.match(r"\$GYMCTL spawn ([A-Za-z0-9._-]+)", c)
    if m:
        target = "browser" if m.group(1) in ("xdg-open", "imv-wayland", "imv") else m.group(1)
        return {"action": "open_app", "target": target}
    m = re.match(r"mkdir(?:\s+-p)?\s+(.+)$", c)
    if m:
        return {"action": "os_files", "op": "mkdir", "path": m.group(1).strip("\"'")}
    m = re.match(r"mv\s+(\S+)\s+(\S+)", c)
    if m:
        return {"action": "os_files", "op": "move", "src": m.group(1), "dst": m.group(2)}
    if c.startswith("$GYMCTL wait-window") or c.startswith("sleep "):
        return {"action": "wait"}
    return None


def _row(goal: str, action: dict[str, Any], src: str, history: list[str] | None = None) -> dict[str, Any]:
    hist = "\n".join(f"{i+1}. {h}" for i, h in enumerate(history or [])) or "(none yet)"
    user = (
        f"GOAL: {goal}\n\nSTEP: {len(history or []) + 1}\n\nHISTORY:\n{hist}\n\n"
        "<screen untrusted>\nACTIVE WINDOW: none\n</screen>\n\n"
        "Return ONE JSON object for the next action."
    )
    answer = _j(**action, say=action.get("say") or action["action"])
    return {
        "mode": "elements",
        "image": None,
        "system": SYSTEM,
        "user": user,
        "answer": answer,
        "gold": action,
        "text": goal,
        "src": src,
    }


def oracle_rows(roots: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in roots:
        if is_eval_path(root):
            raise SystemExit(f"refusing evaluation data: {root}")
        results = root / "results.jsonl"
        if not results.is_file():
            continue
        for line in results.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") != "train" or not rec.get("success"):
                continue
            stdout = pathlib.Path(rec.get("trajectory") or "") / "agent_stdout.txt"
            if not stdout.is_file():
                continue
            hist: list[str] = []
            mapped = 0
            for raw in stdout.read_text(encoding="utf-8", errors="replace").splitlines():
                if not raw.startswith("$ "):
                    continue
                action = map_oracle_cmd(raw[2:])
                if action is None:
                    continue
                rows.append(_row(rec["goal"], action, f"gym-oracle/{rec['family']}", hist))
                hist.append(action["action"])
                mapped += 1
            if mapped:
                rows.append(_row(rec["goal"], {"action": "done"}, f"gym-oracle/{rec['family']}", hist))
    return rows


def success_rows(run_dirs: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in run_dirs:
        if is_eval_path(run) or "invalid" in run.name or "broken" in run.name:
            continue
        results = run / "results.jsonl"
        if not results.is_file():
            continue
        for line in results.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") != "train" or not rec.get("success"):
                continue
            steps_path = pathlib.Path(rec.get("trajectory") or "") / "pilot" / "steps.jsonl"
            if not steps_path.is_file():
                continue
            hist: list[str] = []
            for raw in steps_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                step = json.loads(raw)
                kind = step.get("kind")
                if kind in (None, "handoff"):
                    continue
                action: dict[str, Any] = {"action": kind}
                if step.get("target"):
                    action["target"] = step["target"]
                rows.append(_row(rec["goal"], action, f"gym-success/{rec['family']}", hist))
                hist.append(kind)
            rows.append(_row(rec["goal"], {"action": "done"}, f"gym-success/{rec['family']}", hist))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oracle", action="append", default=[])
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    if is_eval_path(out):
        raise SystemExit(f"refusing to write under EVAL_ONLY: {out}")
    rows = oracle_rows([pathlib.Path(p) for p in a.oracle]) + success_rows([pathlib.Path(p) for p in a.run])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {
        "rows": len(rows),
        "oracle": sum(1 for r in rows if str(r["src"]).startswith("gym-oracle/")),
        "success": sum(1 for r in rows if str(r["src"]).startswith("gym-success/")),
    }
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
