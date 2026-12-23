"""Kaggle kernel: serve Obuntu Actor Pro (GGUF) on a Kaggle GPU for Gym runs on the train split.

The Gym's throwaway VM runs on the laptop; only the model moves. This kernel builds llama.cpp with CUDA at a pinned
tag, starts `llama-server` on the kernel's loopback with a random API key, and exposes it through a Cloudflare quick
tunnel. It prints one line `OBUNTU_SERVE url=<https url> key=<api key>` that the laptop reads with
`kaggle kernels logs`; `tools/kaggle/actor_proxy.py` then serves it on the laptop's 127.0.0.1 (Pilot's loopback rule
holds in the guest). The kernel keeps serving for SERVE_HOURS, then exits.

Data rules: only Gym **train**-split screens (our own VM, made-up data) may go through this. Never EVAL_ONLY tasks
(held-out Gym families, OSWorld, any benchmark): those run on the local GPU.

Inputs: Kaggle dataset `obuntu-actor-pro-gguf` (the IQ4_XS model and its mmproj), internet on, GPU on.
"""
from __future__ import annotations

import os
import pathlib
import secrets
import subprocess
import sys
import time

LLAMA_TAG = os.environ.get("LLAMA_TAG", "b13018")
SERVE_HOURS = float(os.environ.get("SERVE_HOURS", "11"))
CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
WORK = pathlib.Path("/kaggle/working")
SRC = pathlib.Path("/tmp/llama.cpp")


def sh(cmd: str, **kw) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def find(name: str) -> pathlib.Path:
    hits = sorted(pathlib.Path("/kaggle/input").rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under /kaggle/input")
    return hits[0]


def gpu_arch() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return ";".join(sorted({c.replace(".", "") for c in out})) or "75"


def main() -> int:
    model, mmproj = find("obuntu-actor-pro-IQ4_XS.gguf"), find("obuntu-actor-pro-mmproj-q8_0.gguf")
    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
    t0 = time.time()
    sh(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {SRC}")
    sh(f"cmake -S {SRC} -B {SRC}/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='{gpu_arch()}' "
       "-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null")
    sh(f"cmake --build {SRC}/build -j{os.cpu_count() or 4} --target llama-server >/dev/null")
    print(f"build_s={time.time() - t0:.0f}", flush=True)
    key = secrets.token_urlsafe(24)
    log = open(WORK / "llama-server.log", "w")
    # The same serving flags as the laptop's obuntu-pilot-actor unit, plus an API key and no prompt cache in RAM.
    srv = subprocess.Popen([str(SRC / "build/bin/llama-server"), "-m", str(model), "--mmproj", str(mmproj),
                            "--alias", "obuntu-actor-vl", "--host", "127.0.0.1", "--port", "8080",
                            "--n-gpu-layers", "99", "--parallel", "1", "--image-min-tokens", "1024",
                            "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                            "--ctx-size", "4096", "--jinja", "--cache-ram", "0", "--api-key", key],
                           stdout=log, stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(180):
        try:
            urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).read()
            break
        except Exception:
            time.sleep(2)
    else:
        print(open(WORK / "llama-server.log").read()[-3000:], flush=True)
        raise SystemExit("llama-server did not come up")
    sh(f"curl -fsSL -o /tmp/cloudflared {CLOUDFLARED} && chmod +x /tmp/cloudflared")
    tun_log = WORK / "cloudflared.log"
    tun = subprocess.Popen(["/tmp/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8080"],
                           stdout=open(tun_log, "w"), stderr=subprocess.STDOUT)
    url = ""
    for _ in range(120):
        txt = tun_log.read_text(errors="replace")
        for tok in txt.split():
            if tok.startswith("https://") and tok.rstrip("|").endswith(".trycloudflare.com"):
                url = tok.rstrip("|")
        if url:
            break
        time.sleep(1)
    if not url:
        print(tun_log.read_text()[-2000:], flush=True)
        raise SystemExit("no tunnel URL")
    print(f"OBUNTU_SERVE url={url} key={key}", flush=True)
    end = time.time() + SERVE_HOURS * 3600
    while time.time() < end:
        if srv.poll() is not None or tun.poll() is not None:
            print("server or tunnel exited", flush=True)
            break
        time.sleep(60)
        print(f"alive {int(time.time() - t0)}s", flush=True)
    srv.terminate()
    tun.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
