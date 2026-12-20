#!/usr/bin/env python3
"""Export Obuntu's S2 planner: merge the LoRA, convert to GGUF, quantise Q4_K_M, and measure llama.cpp speed.

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/export_s2.py \
        --base /root/obuntu-models/base/Qwen3.5-2B --adapter /root/obuntu-models/s2/adapter \
        --llama /root/obuntu-models/llama.cpp --out /root/obuntu-models/s2/gguf [--name obuntu-s2]

Steps
1. merge: base (bf16, CPU) + LoRA -> merged HF model (safetensors) in OUT/merged (deleted after
   conversion unless --keep-merged).
2. convert: llama.cpp convert_hf_to_gguf.py -> OUT/NAME-bf16.gguf (deleted after quantising unless
   --keep-bf16), then llama-quantize -> OUT/NAME-Q4_K_M.gguf.
3. speed: llama-bench on CPU (build-cpu, --threads, default 4: the CPU is shared) and, if a CUDA build
   exists (build-cuda), on the NVIDIA card (CUDA_VISIBLE_DEVICES=0).
4. smoke: llama-server bound to 127.0.0.1 on a free port (CPU build), the 25 hand-written goals from
   eval_s2.py with the runtime prompt and thinking off; reports valid-plan rate + latency; the server is
   stopped by its PID afterwards (never by name).
Writes OUT/export.json (sizes, sha256, speeds, smoke results).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CUDA_LIB = ""   # --cuda-lib: dir with libcudart/libcublas for the CUDA llama.cpp build (pip wheels, no system CUDA)
sys.path.insert(0, str(HERE))


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge(base: str, adapter: str, out: pathlib.Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base)
    tok.save_pretrained(out)
    for extra in ("chat_template.jinja", "generation_config.json"):
        if (pathlib.Path(base) / extra).exists() and not (out / extra).exists():
            shutil.copy(pathlib.Path(base) / extra, out / extra)


def bench(binary: pathlib.Path, model: pathlib.Path, threads: int, gpu: bool) -> dict:
    env = dict(os.environ)
    args = [str(binary), "-m", str(model), "-p", "512", "-n", "128", "-r", "2", "-o", "json"]
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["LD_LIBRARY_PATH"] = CUDA_LIB
        args += ["-ngl", "99"]
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        args += ["-t", str(threads), "-ngl", "0"]
    r = subprocess.run(["nice", "-n", "19"] + args, capture_output=True, text=True, env=env, timeout=1800)
    try:
        rows = json.loads(r.stdout)
    except ValueError:
        return {"error": (r.stderr or r.stdout)[-800:]}
    out = {}
    for x in rows:
        key = "prompt_tok_s" if x.get("n_prompt") else "gen_tok_s"
        out[key] = round(float(x.get("avg_ts", 0)), 1)
    out["threads"] = None if gpu else threads
    return out


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def smoke(server_bin: pathlib.Path, model: pathlib.Path, threads: int, gpu: bool) -> dict:
    import eval_s2 as E
    from computer import planner as PL
    port = free_port()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0" if gpu else ""
    if gpu:
        env["LD_LIBRARY_PATH"] = CUDA_LIB
    args = [str(server_bin), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "4096",
            "-np", "1", "--jinja"] + (["-ngl", "99"] if gpu else ["-t", str(threads), "-ngl", "0"])
    proc = subprocess.Popen(["nice", "-n", "19"] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        rows, lat, gen = [], [], 0
        for h in E.HAND_GOALS:
            body = {"messages": [{"role": "system", "content": PL.SYSTEM_PROMPT},
                                 {"role": "user", "content": E.user_msg(h['goal'])}],
                    "temperature": 0, "max_tokens": 640, "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            resp = json.loads(urllib.request.urlopen(req, timeout=600).read())
            lat.append(time.time() - t)
            gen += int(resp.get("usage", {}).get("completion_tokens", 0))
            steps, strict = E.parse(resp["choices"][0]["message"]["content"])
            rows.append(E.score_hand(steps, strict, h))
        return {"device": "cuda" if gpu else f"cpu x{threads}", "n": len(rows),
                "valid": E.mean(rows, "valid"), "hand_pass": E.mean(rows, "hand_pass"),
                "latency_s_mean": round(sum(lat) / len(lat), 2), "latency_s_p50": round(sorted(lat)[len(lat) // 2], 2),
                "gen_tok_s_end_to_end": round(gen / sum(lat), 1)}
    finally:
        proc.terminate()                # our own PID only
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--llama", type=pathlib.Path, required=True, help="llama.cpp checkout with build-cpu[/build-cuda]")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--name", default="obuntu-s2")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cuda-lib", default="", help="LD_LIBRARY_PATH for the CUDA build (e.g. pip nvidia/cu13/lib)")
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--keep-bf16", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--no-gpu", action="store_true", help="CPU only, even if a CUDA llama.cpp build exists (GPU in use)")
    ap.add_argument("--prune-english", action="store_true", help="losslessly prune non-Latin/multilingual tokens before GGUF conversion")
    ap.add_argument("--imatrix", type=pathlib.Path, default=None,
                    help="precomputed llama.cpp importance matrix to quantise with")
    ap.add_argument("--imatrix-calib", type=pathlib.Path, default=None,
                    help="training-split calibration text (make_imatrix.py calib); computes the imatrix first")
    ap.add_argument("--imatrix-chunks", type=int, default=200)
    a = ap.parse_args(argv)
    import make_imatrix
    global CUDA_LIB
    CUDA_LIB = a.cuda_lib
    a.out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"name": a.name, "base": pathlib.Path(a.base).name, "quant": a.quant, "english_pruned": a.prune_english}
    merged = a.out / "merged"
    export_src = a.out / "merged-en" if a.prune_english else merged
    bf16 = a.out / f"{a.name}-bf16.gguf"
    q = a.out / f"{a.name}-{a.quant}.gguf"
    t0 = time.time()
    if not q.exists():
        if not bf16.exists():
            if not (merged / "config.json").exists():
                merge(a.base, a.adapter, merged)
            if a.prune_english:
                import prune_vocab_en
                if not (export_src / "config.json").exists():
                    rep["vocab_prune"] = prune_vocab_en.prune_checkpoint(merged, export_src)
                prune_vocab_en.convert_to_gguf(a.llama, a.base, export_src, bf16, outtype="bf16", mmproj=False)
            else:
                env = dict(os.environ, PYTHONPATH=str(a.llama / "gguf-py"), CUDA_VISIBLE_DEVICES="")
                subprocess.run(["nice", "-n", "19", sys.executable, str(a.llama / "convert_hf_to_gguf.py"), str(merged),
                                "--outtype", "bf16", "--outfile", str(bf16)], check=True, env=env)
        imat = a.imatrix
        if imat is None and a.imatrix_calib is not None:
            imat = a.out / f"{a.name}.imatrix"
            rep["imatrix"] = make_imatrix.run_imatrix(a.llama, bf16, a.imatrix_calib, imat,
                                                      chunks=a.imatrix_chunks, threads=a.threads)
        elif imat is not None:
            rep["imatrix"] = {"file": imat.name, "sha256": make_imatrix.sha256(imat)}
        subprocess.run(["nice", "-n", "19", *make_imatrix.quantize_argv(
            str(a.llama / "build-cpu/bin/llama-quantize"), bf16, q, a.quant, a.threads, imat)], check=True)
    rep["export_seconds"] = round(time.time() - t0, 1)
    rep["gguf"] = {"file": q.name, "bytes": q.stat().st_size, "mib": round(q.stat().st_size / 2**20, 1), "sha256": sha256(q)}
    if bf16.exists():
        rep["bf16_mib"] = round(bf16.stat().st_size / 2**20, 1)
        if not a.keep_bf16:
            bf16.unlink()
    if export_src != merged and export_src.exists() and not a.keep_merged:
        shutil.rmtree(export_src)
    if merged.exists() and not a.keep_merged:
        shutil.rmtree(merged)
    rep["bench_cpu"] = bench(a.llama / "build-cpu/bin/llama-bench", q, a.threads, gpu=False)
    cuda_bench = a.llama / "build-cuda/bin/llama-bench"
    if cuda_bench.exists() and not a.no_gpu:
        rep["bench_gpu"] = bench(cuda_bench, q, a.threads, gpu=True)
    if not a.skip_smoke:
        rep["smoke_cpu"] = smoke(a.llama / "build-cpu/bin/llama-server", q, a.threads, gpu=False)
        cuda_srv = a.llama / "build-cuda/bin/llama-server"
        if cuda_srv.exists() and not a.no_gpu:
            rep["smoke_gpu"] = smoke(cuda_srv, q, a.threads, gpu=True)
    (a.out / "export.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
