#!/usr/bin/env python3
"""Interleaved A/B of vision-actor engines (llama-server, obuntu-inferd, other builds or flags) on one GPU.

Both engines rarely fit in 8 GB together and the laptop is never idle, so the suite is cut into shards
and every shard runs on each arm in turn (order rotates), restarting the engine in between. Each arm ends up
with one bench_industry-style file (per-item hit and latency) that compare_runs.py can pair.

  engine_ab.py --bench-dir DIR --suite groundcua-dev --limit 120 --shards 4 --out OUT --arms ARMS.json
  engine_ab.py --report OUT            (tables again from the saved runs)

ARMS.json: {"name": {"cmd": ["binary", "..."], "env": {"LD_LIBRARY_PATH": "..."}, "kind": "server"|"inferd",
                     "bench": ["--image-format", "BMP"]}}   ("bench" and "env" are optional)
In cmd, {port} and {sock} are filled in. The first arm is the baseline. Take the GPU lock before calling this.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_runs  # noqa: E402

STAGES = ("prep_ms", "encode_ms", "image_ms", "text_ms", "decode_ms")


def rotated(arms: list[str], shard: int) -> list[str]:
    k = shard % len(arms)
    return arms[k:] + arms[:k]


def med(v: list[float]) -> float:
    return round(statistics.median(v), 1) if v else 0.0


def wait_ready(kind: str, addr: str, proc: subprocess.Popen, timeout: float = 120) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited with {proc.returncode}")
        try:
            if kind == "server":
                with urllib.request.urlopen(f"http://127.0.0.1:{addr}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            else:
                with socket.socket(socket.AF_UNIX) as s:
                    s.connect(addr)
                    return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError("engine did not become ready")


def run_shard(name: str, arm: dict[str, Any], a: argparse.Namespace, shard: int, tmp: str) -> dict[str, Any]:
    out = a.out / "shards" / f"{name}-{shard}"
    done = out / f"{a.suite}.json"
    if done.is_file():  # resume after an interruption
        return json.loads(done.read_text(encoding="utf-8"))
    kind, port, sock = arm["kind"], str(a.port), os.path.join(tmp, "e.sock")
    cmd = [os.path.expanduser(c.replace("{port}", port).replace("{sock}", sock)) for c in arm["cmd"]]
    env = {**os.environ, **{k: os.path.expanduser(v) for k, v in arm.get("env", {}).items()}}
    pathlib.Path(sock).unlink(missing_ok=True)
    with open(a.out / f"{name}.log", "ab") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            wait_ready(kind, port if kind == "server" else sock, proc)
            where = ["--server", f"http://127.0.0.1:{port}/v1"] if kind == "server" else ["--inferd", sock]
            subprocess.run([sys.executable, str(HERE.parent / "training/actor/bench_industry.py"), "--bench-dir", str(a.bench_dir),
                            "--suites", a.suite, "--limit", str(a.limit), "--shard", f"{shard}/{a.shards}", *where,
                            "--crop-zoom", "1024", "--cascade-tight", "512", "--cascade-agree-thresh", "0.03", *arm.get("bench", []),
                            "--out", str(out)], check=True, stdout=log)
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return json.loads(done.read_text(encoding="utf-8"))


def merge(shards: list[dict[str, Any]]) -> dict[str, Any]:
    items = sorted((r for s in shards for r in s["items"]), key=lambda r: r["i"])
    return {"benchmark": shards[0]["benchmark"], "n": len(items), "accuracy": round(sum(r["hit"] for r in items) / max(1, len(items)), 4),
            "seconds": round(sum(r["ms"] for r in items) / 1e3, 1), "items": items}


def report(runs: dict[str, dict[str, Any]]) -> str:
    names = list(runs)
    base = runs[names[0]]
    bms = {r["i"]: r["ms"] for r in base["items"]}
    lines = ["| Arm | n | Accuracy | Wins/losses | p | Median ms/item | Mean ms/item | Median paired speed-up |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        run = runs[n]
        ms = [r["ms"] for r in run["items"]]
        p = compare_runs.paired(base["items"], run["items"])
        ratio = statistics.median(bms[r["i"]] / r["ms"] for r in run["items"] if r["i"] in bms)
        lines.append(f"| {n} | {len(ms)} | {100 * run['accuracy']:.2f}% | {p['wins']}/{p['losses']} | {p['p_value']:.3f} | "
                     f"{med(ms):.0f} | {statistics.mean(ms):.0f} | {ratio:.2f}x |")
    lines += ["", "| Arm | Stage | Calls | Image tokens | " + " | ".join(s[:-3] for s in STAGES) + " |", "|---" * (4 + len(STAGES)) + "|"]
    for n in names:
        by: dict[str, list[dict[str, Any]]] = {}
        for r in runs[n]["items"]:
            for c in r.get("calls", []):
                by.setdefault(c["stage"] + (" (cached)" if c["cached"] else ""), []).append(c)
        for stage, cs in by.items():
            lines.append(f"| {n} | {stage} | {len(cs)} | {med([c['image_tokens'] for c in cs]):.0f} | "
                         + " | ".join(f"{med([c[s] for c in cs]):.1f}" for s in STAGES) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-dir", type=pathlib.Path)
    ap.add_argument("--suite", default="groundcua-dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--arms", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--report", type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.report:
        order = json.loads((a.report / "arms.json").read_text(encoding="utf-8"))
        print(report({n: json.loads((a.report / f"{n}.json").read_text(encoding="utf-8")) for n in order}))
        return 0
    if not (a.arms and a.out and a.bench_dir):
        ap.error("--arms, --out and --bench-dir are required")
    arms = json.loads(a.arms.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "arms.json").write_text(json.dumps(arms, indent=1), encoding="utf-8")
    got: dict[str, list[dict[str, Any]]] = {n: [] for n in arms}
    with tempfile.TemporaryDirectory(dir=os.environ.get("XDG_RUNTIME_DIR")) as tmp:
        for shard in range(a.shards):
            for n in rotated(list(arms), shard):
                got[n].append(run_shard(n, arms[n], a, shard, tmp))
                print(f"shard {shard + 1}/{a.shards} {n} done", flush=True)
    runs = {n: merge(s) for n, s in got.items()}
    for n, r in runs.items():
        (a.out / f"{n}.json").write_text(json.dumps(r), encoding="utf-8")
    text = report(runs)
    (a.out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
