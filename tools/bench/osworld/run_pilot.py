#!/usr/bin/env python3
"""Run Obuntu Pilot (pilot_agent.ObuntuPilotAgent) through OSWorld's own runner (EVAL_ONLY).

Run from an OSWorld-V2 checkout pinned to `osworld-v2.1`, with this repository on the path:

    cd ~/obuntu-models/benchmarks/osworld-v2/src
    uv run python /path/to/obuntu-ai/tools/bench/osworld/run_pilot.py \
        --provider_name docker --headless --observation_type screenshot_a11y_tree --max_steps 500 \
        --pilot-url http://127.0.0.1:8080/v1 --pilot-model obuntu-actor-vl --pilot-ground retry \
        --result_dir ~/obuntu-models/benchmarks/osworld-v2/results --domain <domain>

Everything else (`--test_all_meta_path`, `--domain`, `--max_steps`, the provider, task loading, the checkers,
resuming unfinished tasks) is OSWorld's own `run.py`, unchanged. Only the agent is swapped in, and each task's
`clicks.jsonl` (Pilot's per-click log) is written next to OSWorld's `traj.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def split_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pilot-url", default=os.environ.get("OBUNTU_PILOT_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--pilot-model", default="obuntu-actor-vl")
    ap.add_argument("--pilot-ground", default="retry", choices=("off", "a11y", "snap", "retry"))
    return ap.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    pa, rest = split_args(sys.argv[1:] if argv is None else argv)
    sys.path.insert(0, os.getcwd())     # the OSWorld checkout
    sys.path.insert(0, str(HERE))
    os.makedirs("logs", exist_ok=True)  # run.py opens its log files at import
    import lib_run_single  # type: ignore
    import run as osworld_run  # type: ignore
    from pilot_agent import ObuntuPilotAgent

    agents: list[ObuntuPilotAgent] = []

    def make_agent(**kw):  # run.test() builds the agent with PromptAgent(...) keyword arguments
        a = ObuntuPilotAgent(base_url=pa.pilot_url, model=pa.pilot_model, ground_mode=pa.pilot_ground,
                             observation_type=kw.get("observation_type", "screenshot_a11y_tree"))
        agents.append(a)
        return a

    osworld_run.PromptAgent = make_agent
    orig_setup = lib_run_single.setup_logger

    def setup_logger(example, example_result_dir):   # each task's folder gets Pilot's click log
        for a in agents:
            a.log_dir = pathlib.Path(example_result_dir)
        return orig_setup(example, example_result_dir)

    lib_run_single.setup_logger = setup_logger

    sys.argv = [sys.argv[0], *rest]
    args = osworld_run.config()
    args.model = f"obuntu-pilot-{pa.pilot_model}-ground-{pa.pilot_ground}"   # names the result folder
    out = pathlib.Path(args.result_dir, args.action_space, args.observation_type, args.model)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "pilot": vars(pa)}, indent=1))
    meta_path = args.test_all_meta_path
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if args.domain != "all":
        meta = {args.domain: meta[args.domain]}
    todo = osworld_run.get_unfinished(args.action_space, args.model, args.observation_type, args.result_dir, meta)
    osworld_run.test(args, todo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
