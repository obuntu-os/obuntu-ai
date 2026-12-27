#!/usr/bin/env python3
"""Score an S2 planner GGUF on the S2 gate sets through llama-server, with eval_s2.py's scoring.

    s2_gguf_gates.py MODEL.gguf OUT.json --engine LLAMA_BIN_DIR --real REAL.jsonl --test PLANS_TEST.jsonl \\
        [--test-n 200] [--no-system] [--port 8138] [--threads 4] [--parallel 4]

Sets: real (people's goals, gold plans), test (gen_plans test split, seeded sample of --test-n, seed 11) and
the 25 hand-written goals of eval_s2.HAND_GOALS. Each goal is sent as the runtime sends it: planner.SYSTEM_PROMPT
plus "Goal: ...", temperature 0, 640 new tokens, thinking off. --no-system drops the system message, for the
S2-scratch planners, which are trained without it (tools/training/scratch/sft_s2_scratch.py).

The output keeps the per-item rows (`<set>_items`), and next to it one `OUT.<set>.<metric>.json` per metric with
compare_runs.py items ({"i", "key", "hit"}), so two runs go straight through tools/bench/promotion_gate.py.
The server runs as a transient systemd user unit with a memory cap, CPU only. Use the patched build of
tools/llamacpp/engram/ for an Engram GGUF; it serves plain Llama GGUFs unchanged.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import random
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def request(goal: str, system: str | None, user_msg) -> dict:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_msg(goal)}]
    return {"messages": msgs, "temperature": 0, "max_tokens": 640, "seed": 0, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}


def gate_items(rows: list[dict], scored: list[dict], metric: str) -> list[dict]:
    """compare_runs.py per-item records for one metric of one set."""
    return [{"i": i, "key": r["goal"], "hit": bool(sc.get(metric))} for i, (r, sc) in enumerate(zip(rows, scored))]


def summarise(rows: list[dict]) -> dict:
    import eval_s2 as E
    return {k: E.mean(rows, k) for k in rows[0]} | {"n": len(rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--engine", type=pathlib.Path, required=True, help="directory with llama-server")
    ap.add_argument("--real", type=pathlib.Path, required=True)
    ap.add_argument("--test", type=pathlib.Path, required=True)
    ap.add_argument("--test-n", type=int, default=200)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--port", type=int, default=8138)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--memory", default="8G")
    a = ap.parse_args(argv)
    # llama-server runs as a systemd user unit, not in this directory: every path it gets must be absolute
    a.model, a.engine = a.model.expanduser().resolve(), a.engine.expanduser().resolve()
    if not a.model.is_file():
        raise SystemExit(f"no such GGUF: {a.model}")

    import eval_s2 as E
    import intent_kinds_eval as I
    real = load(a.real)
    test = load(a.test)
    random.Random(11).shuffle(test)
    test = test[:a.test_n]
    if I.port_in_use(a.port):
        raise SystemExit(f"port {a.port} is in use")
    unit = f"s2-gguf-gates-{a.port}"
    system = None if a.no_system else E.PL.SYSTEM_PROMPT
    subprocess.run(I.server_command(a.model, a.port, unit=unit, engine=a.engine, memory=a.memory, threads=a.threads,
                                    parallel=a.parallel), check=True)
    try:
        if not I.wait_ready(a.port):
            raise SystemExit("llama-server did not become ready")
        url = f"http://127.0.0.1:{a.port}/v1/chat/completions"

        def ask(goal: str):
            d = I.post_json(url, request(goal, system, E.user_msg), 900)
            return E.parse(d["choices"][0]["message"]["content"])

        res: dict = {"model": str(a.model), "system_prompt": not a.no_system}
        with concurrent.futures.ThreadPoolExecutor(a.parallel) as ex:
            for name, rows, score in (
                    ("real", real, lambda r, p: E.score_test(*p, json.loads(r["messages"][2]["content"])["steps"])),
                    ("test", test, lambda r, p: E.score_test(*p, json.loads(r["messages"][2]["content"])["steps"])),
                    ("hand", E.HAND_GOALS, lambda h, p: E.score_hand(*p, h))):
                items = [score(r, p) for r, p in zip(rows, ex.map(ask, [r["goal"] for r in rows]))]
                res[name] = summarise(items)
                res[name + "_items"] = items
                print(name, json.dumps(res[name]), flush=True)
    finally:
        subprocess.run(["systemctl", "--user", "stop", unit], check=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res) + "\n")
    for name, rows in (("real", real), ("test", test), ("hand", E.HAND_GOALS)):
        for metric in res[name + "_items"][0]:
            suite = a.out.with_name(f"{a.out.stem}.{name}.{metric}.json")
            suite.write_text(json.dumps({"items": gate_items(rows, res[name + "_items"], metric)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
