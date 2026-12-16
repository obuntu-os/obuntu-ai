#!/usr/bin/env python3
"""GUI-Owl on the GPU with llama.cpp: seconds per screen and grounding accuracy per engine setting.

EVALUATION ONLY: the Obuntu grounding set (/root/obuntu-models/grounding-eval source, marked EVAL_ONLY) is
used to compare engine settings; nothing is trained or tuned on it. Starts its own llama-server on
127.0.0.1 (stopped by PID at the end), one config at a time.

  python3 tools/bench/owl_gpu_bench.py --server /path/llama-server --gguf-dir DIR --data records.jsonl \
      --limit 100 --out results.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))
from eval_grounding import OWL_PROMPT, hit, parse_point, sample  # noqa: E402

CONFIGS = {
    "q8_fa_f16kv": dict(model="Q8_0", fa="on", kv="f16", edge=0),
    "q4_fa_f16kv": dict(model="Q4_K_M", fa="on", kv="f16", edge=0),
    "q4_nofa": dict(model="Q4_K_M", fa="off", kv="f16", edge=0),
    "q4_fa_q8kv": dict(model="Q4_K_M", fa="on", kv="q8_0", edge=0),
    "q4_fa_edge1280": dict(model="Q4_K_M", fa="on", kv="f16", edge=1280),
    "q4_fa_edge1024": dict(model="Q4_K_M", fa="on", kv="f16", edge=1024),
    "q4_fa_edge768": dict(model="Q4_K_M", fa="on", kv="f16", edge=768),
    "q8_fa_edge1536": dict(model="Q8_0", fa="on", kv="f16", edge=1536),
    "q8_fa_edge1280": dict(model="Q8_0", fa="on", kv="f16", edge=1280),
    "q8_fa_edge1024": dict(model="Q8_0", fa="on", kv="f16", edge=1024),
}


def image_b64(path: str, edge: int) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if edge and max(im.size) > edge:
        s = edge / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def post(port: int, payload: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_config(name: str, c: dict, a, rows: list[dict], port: int) -> dict:
    gg = pathlib.Path(a.gguf_dir)
    env = {**os.environ, "LD_LIBRARY_PATH": str(pathlib.Path(a.server).parent), "CUDA_VISIBLE_DEVICES": "0"}
    cmd = [a.server, "-m", str(gg / f"gui-owl-1.5-2b-{c['model']}.gguf"), "--mmproj", str(gg / "mmproj-gui-owl-1.5-2b-f16.gguf"),
           "-ngl", "99", "-fa", c["fa"], "-ctk", c["kv"], "-ctv", c["kv"], "-c", "8192", "-np", "1", "--port", str(port),
           "--host", "127.0.0.1", "--no-webui"]
    log = open(f"{a.out}.{name}.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                break
            except Exception:
                if p.poll() is not None:
                    return {"error": "server exited (see log)"}
                time.sleep(0.5)
        load_s = round(time.time() - t0, 1)
        ok = n = unparsed = 0
        times = []
        base = pathlib.Path(a.data).parent
        for i, r in enumerate(rows):
            img = base / r["image"]
            payload = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64(str(img), c["edge"])}},
                {"type": "text", "text": OWL_PROMPT.format(instr=r["instruction"])}]}], "max_tokens": 48, "temperature": 0}
            t = time.perf_counter()
            try:
                out = post(port, payload)["choices"][0]["message"]["content"]
            except Exception as e:  # noqa: BLE001
                out = ""
            dt = time.perf_counter() - t
            if i >= 3:                     # first requests warm the graph / caches
                times.append(dt)
            pt = parse_point(out, r["width"], r["height"], 1000.0)
            unparsed += pt is None
            ok += hit(pt, r["target"]["bbox"])
            n += 1
        times.sort()
        vram = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout
        mine = [x for x in vram.splitlines() if x.startswith(str(p.pid))]
        return {"accuracy": round(ok / max(1, n), 4), "n": n, "unparsed": unparsed, "load_s": load_s,
                "s_per_screen_median": round(times[len(times) // 2], 3) if times else None,
                "s_per_screen_p90": round(times[int(len(times) * .9)], 3) if times else None, "vram": mine[0].split(",")[1].strip() if mine else ""}
    finally:
        p.terminate()
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = sample([json.loads(x) for x in open(a.data)], a.limit)
    res = {}
    for name in a.configs.split(","):
        res[name] = run_config(name, CONFIGS[name], a, rows, a.port)
        print(name, res[name], flush=True)
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
