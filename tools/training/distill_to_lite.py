#!/usr/bin/env python3
"""Build an Actor Lite distillation mix from local teachers.

S2 is the planner teacher. Actor Lite is the student. Rows stay on the train
split. Held-out and EVAL_ONLY files are refused. Nothing is uploaded.

    python3 tools/training/distill_to_lite.py \
        --actor-train ~/obuntu-models/intent-kinds/train/intent_kinds_actor.jsonl \
        --s2-train ~/obuntu-models/intent-kinds/train/intent_kinds_s2.jsonl \
        --eval ~/obuntu-models/intent-kinds/heldout \
        --out ~/obuntu-models/distill-lite
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
from decontam import Decontaminator, guard_paths, is_eval_path  # noqa: E402

PLAN_SYSTEM = (
    "You are Obuntu Actor Lite, the local on-device model. Talk and plan on this "
    "computer with no cloud and no token cost. Reply with one JSON object. "
    "For a plan use {\"steps\":[...]} with kinds command, compose, gui, lookup, ask. "
    "Settings are one command step. Never send, buy, post or delete without asking."
)


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _refuse_eval(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if is_eval_path(path):
        raise SystemExit(f"refusing evaluation data: {path}")
    if any(r.get("EVAL_ONLY") or r.get("split") == "heldout" for r in rows):
        raise SystemExit(f"refusing rows marked EVAL_ONLY or heldout: {path}")


def actor_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    _refuse_eval(path, rows)
    out = []
    for r in rows:
        if not r.get("user") or not (r.get("answer") or r.get("assistant")):
            continue
        out.append({
            "mode": r.get("mode") or "elements",
            "image": None,
            "system": r["system"],
            "user": r["user"],
            "answer": r.get("answer") or r["assistant"],
            "gold": r.get("gold"),
            "text": r.get("text") or "",
            "src": f"distill/actor/{r.get('src') or 'train'}",
        })
    return out


def s2_plan_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    _refuse_eval(path, rows)
    out = []
    for r in rows:
        messages = r.get("messages") or []
        assistant = next((m.get("content") for m in messages if m.get("role") == "assistant"), "")
        goal = r.get("goal") or ""
        if not goal or not assistant:
            continue
        try:
            plan = json.loads(assistant)
        except json.JSONDecodeError:
            continue
        if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
            continue
        out.append({
            "mode": "plan",
            "image": None,
            "system": PLAN_SYSTEM,
            "user": f"GOAL: {goal}\n\nReturn ONE JSON plan.",
            "answer": json.dumps({"steps": plan["steps"]}, ensure_ascii=False),
            "gold": {"steps": plan["steps"]},
            "text": goal,
            "src": f"distill/s2/{r.get('source') or 'train'}",
        })
    return out


def talk_rows(actor: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spoken computer requests become Lite talk rows: same goal, same local action."""
    out = []
    for r in actor:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        out.append({
            "mode": "talk",
            "image": None,
            "system": (
                "You are Obuntu, talking on this computer. No cloud, no token cost. "
                "If the person asked for a desktop action, reply with the Pilot JSON action. "
                "Otherwise reply with one short sentence."
            ),
            "user": text,
            "answer": r["answer"],
            "gold": r.get("gold"),
            "text": text,
            "src": "distill/talk",
        })
    return out


def extra_rows(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in paths:
        rows = _read_jsonl(path)
        _refuse_eval(path, rows)
        out.extend(rows)
    return out


def build_mix(
    actor_train: pathlib.Path,
    s2_train: pathlib.Path,
    eval_paths: list[pathlib.Path],
    extra_paths: list[pathlib.Path] | None = None,
    base_mix_path: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    check = [actor_train, s2_train, *(extra_paths or [])]
    if base_mix_path is not None:
        check.append(base_mix_path)
    guard_paths(check)
    base = extra_rows([base_mix_path]) if base_mix_path is not None else []
    actor = actor_rows(actor_train)
    plans = s2_plan_rows(s2_train)
    talk = talk_rows(actor)
    extra = extra_rows(extra_paths or [])
    mix = base + actor + plans + talk + extra
    if not eval_paths:
        return mix
    decon = Decontaminator(eval_paths)
    return [r for r in mix if decon.keep(r)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actor-train", required=True)
    ap.add_argument("--s2-train", required=True)
    ap.add_argument("--base-mix", default="", help="Original click/gym-step train_text_actor.jsonl to retain")
    ap.add_argument("--eval", action="append", default=[])
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    actor_train = pathlib.Path(a.actor_train)
    s2_train = pathlib.Path(a.s2_train)
    base_mix = pathlib.Path(a.base_mix) if a.base_mix else None
    eval_paths = [pathlib.Path(p) for p in a.eval]
    extra_paths = [pathlib.Path(p) for p in a.extra]
    out_dir = pathlib.Path(a.out)
    if is_eval_path(out_dir):
        raise SystemExit(f"refusing to write under EVAL_ONLY: {out_dir}")

    mix = build_mix(actor_train, s2_train, eval_paths, extra_paths, base_mix_path=base_mix)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train_text_actor.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in mix:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {
        "rows": len(mix),
        "actor": sum(1 for r in mix if str(r.get("src", "")).startswith("distill/actor")),
        "s2": sum(1 for r in mix if str(r.get("src", "")).startswith("distill/s2")),
        "talk": sum(1 for r in mix if r.get("src") == "distill/talk"),
        "gym": sum(1 for r in mix if str(r.get("src", "")).startswith("gym-")),
        "student": "obuntu-actor-lite",
        "teachers": ["obuntu-s2", "obuntu-actor-lite"],
        "local_only": True,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
