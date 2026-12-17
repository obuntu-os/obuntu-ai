#!/usr/bin/env python3
"""Closed-loop GUI self-play for Obuntu Actor inside a throwaway headless Gym VM (TRAIN split only).

Starts a local loopback-only `llama-server` serving our open-weight GGUF Actor (`obuntu-actor-Q8_0.gguf`
+ `obuntu-actor-mmproj-f16.gguf`) on 127.0.0.1:<port>, reverse-tunnels it into the throwaway VM as
127.0.0.1:8080 via `tools/gym/gym.py run --host-model-port`, and records verified GUI trajectories +
pass/fail DPO pairs for rejection-sampling fine-tuning (Actor v0.3+ and Verifier v3+).

Never trains on or runs held-out / EVAL_ONLY tasks when recording training data.

    python3 tools/gym/selfplay.py \
      --model ~/obuntu-models/release/obuntu-actor/obuntu-actor-Q8_0.gguf \
      --mmproj ~/obuntu-models/release/obuntu-actor/obuntu-actor-mmproj-f16.gguf \
      --llama /root/obuntu-models/llama.cpp \
      --tasks ~/obuntu-models/gym/tasks-real-apps/train/*.json \
      --out ~/obuntu-models/gym/selfplay-run1
"""
from __future__ import annotations

import argparse
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools/datasets"))
import decontam  # noqa: E402
import obuntu_paths as _paths  # noqa: E402

DEFAULT_AGENT = (
    "obuntu-computer run --json --no-confirm --no-plan --provider local-openai "
    "--model obuntu-actor --vision --task-id {task_id} --max-steps {max_steps} -- {goal}"
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_argv(server_bin: pathlib.Path, model: pathlib.Path, mmproj: pathlib.Path | None,
                port: int, *, gpu: bool, threads: int, ctx: int = 4096) -> list[str]:
    argv = [
        "nice", "-n", "19", str(server_bin),
        "-m", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-np", "1",
        "--alias", "obuntu-actor",
    ]
    if mmproj is not None:
        argv += ["--mmproj", str(mmproj)]
    if gpu:
        argv += ["-ngl", "99", "--flash-attn", "on"]
    else:
        argv += ["-t", str(threads), "-ngl", "0"]
    return argv


def gym_argv(*, tasks: str, out: pathlib.Path, record: pathlib.Path, port: int,
             attempts: int, cpus: int, mem: int, max_tasks: int, per_family: int,
             agent: str, only: str = "") -> list[str]:
    argv = [
        sys.executable, str(HERE / "gym.py"), "run",
        "--split", "train",
        "--tasks", tasks,
        "--agent", agent,
        "--host-model-port", str(port),
        "--attempts", str(attempts),
        "--cpus", str(cpus),
        "--mem", str(mem),
        "--record", str(record),
        "--record-shots",
        "--out", str(out),
    ]
    if max_tasks > 0:
        argv += ["--max-tasks", str(max_tasks)]
    if per_family > 0:
        argv += ["--per-family", str(per_family)]
    if only:
        argv += ["--only", only]
    return argv


def wait_health(port: int, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy on 127.0.0.1:{port} within {timeout_s:.0f}s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True, help="path to obuntu-actor GGUF")
    ap.add_argument("--mmproj", type=pathlib.Path, default=None, help="path to obuntu-actor mmproj GGUF")
    ap.add_argument("--llama", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/llama.cpp"))
    ap.add_argument("--tasks", default=str(HERE / "tasks/*.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--record", type=pathlib.Path, default=_paths.models_dir() / "gym/trajectories-selfplay")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=20)
    ap.add_argument("--per-family", type=int, default=3)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gpu", action="store_true", help="serve Actor GGUF on NVIDIA GPU (hold gpu.lock externally)")
    ap.add_argument("--cuda-lib", default="")
    ap.add_argument("--agent", default=DEFAULT_AGENT)
    ap.add_argument("--dry-run", action="store_true", help="print commands without starting server or VM")
    a = ap.parse_args(argv)

    # Refuse any EVAL_ONLY / heldout task source
    decontam.guard_paths([pathlib.Path(a.tasks).parent])
    if "heldout" in a.tasks.lower():
        raise SystemExit("refusing to run self-play training on heldout tasks")

    srv_bin = a.llama / ("build-cuda/bin/llama-server" if a.gpu else "build-cpu/bin/llama-server")
    port = free_port()
    s_argv = server_argv(srv_bin, a.model, a.mmproj, port, gpu=a.gpu, threads=a.threads)
    g_argv = gym_argv(
        tasks=a.tasks, out=a.out, record=a.record, port=port, attempts=a.attempts,
        cpus=a.cpus, mem=a.mem, max_tasks=a.max_tasks, per_family=a.per_family,
        agent=a.agent, only=a.only,
    )
    if a.dry_run:
        print("SERVER:", " ".join(s_argv))
        print("GYM:", " ".join(g_argv))
        return 0

    if not srv_bin.is_file():
        raise SystemExit(f"llama-server not found: {srv_bin}")
    if not a.model.is_file():
        raise SystemExit(f"model GGUF not found: {a.model}")

    env = dict(os.environ)
    if a.gpu:
        env["CUDA_VISIBLE_DEVICES"] = "0"
        if a.cuda_lib:
            env["LD_LIBRARY_PATH"] = a.cuda_lib
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""

    a.out.mkdir(parents=True, exist_ok=True)
    srv_log = (a.out / "llama-server.log").open("wb")
    proc = subprocess.Popen(s_argv, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_health(port)
        r = subprocess.run(g_argv, check=False)
        if r.returncode == 0:
            subprocess.run(
                [sys.executable, str(HERE / "gym.py"), "export", str(a.out), "--out", str(a.out / "export")],
                check=False,
            )
        return r.returncode
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()


if __name__ == "__main__":
    sys.exit(main())
