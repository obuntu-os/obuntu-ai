#!/usr/bin/env python3
"""Local talk and computer-use route. No cloud, no token cost.

    python3 tools/router/talk.py "turn the volume down"
    python3 tools/router/talk.py --spoken "open firefox"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import obuntu_router as R  # noqa: E402
import specialist_mode as SM  # noqa: E402


def route_utterance(text: str, *, spoken: bool = False, hw: R.HardwareProfile | None = None) -> dict:
    hw = hw or R.detect_hardware()
    help_ = SM.os_help(text)
    jobs = SM.talk_jobs(spoken=spoken, one_step_command=help_ is not None)
    if help_ and help_["kind"] == "files":
        jobs = tuple("os" if j == "command" else j for j in jobs)
    decisions = []
    for job in jobs:
        decisions.append(R.route_job(job, hw).__dict__)
    return {
        "text": text,
        "local_only": True,
        "token_cost": False,
        "os_help": help_,
        "jobs": list(jobs),
        "decisions": decisions,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("text")
    ap.add_argument("--spoken", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(route_utterance(a.text, spoken=a.spoken), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
