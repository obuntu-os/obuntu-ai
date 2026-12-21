#!/usr/bin/env python3
"""Benchmark QLoRA with the base decoder layers resident on the GPU vs streamed from pinned RAM (stream_offload.py).

    export CUDA_VISIBLE_DEVICES=0
    PY=/root/obuntu-models/venv-gpu/bin/python
    $PY tools/training/bench_stream_offload.py --pcie                                   # H2D/D2H GB/s
    $PY tools/training/bench_stream_offload.py --model Qwen/Qwen3-1.7B --mode resident --data DIR/plans_train.jsonl
    $PY tools/training/bench_stream_offload.py --model Qwen/Qwen3-1.7B --mode streamed --data DIR/plans_train.jsonl
    $PY tools/training/bench_stream_offload.py --model Qwen/Qwen3-8B --mode streamed --cpu-embeddings --max-gpu-gb 4

Both modes build the same model: NF4 + double quant + bf16 compute on the decoder linears, lm_head and
embeddings bf16, LoRA r=16 on all linears, non-reentrant checkpointing, chunked CE (train_s2.lm_loss) and
AdamW on the LoRA weights. Resident uses transformers' BitsAndBytesConfig loaded onto the GPU. Streamed
loads bf16 on the CPU and quantises one layer at a time on the GPU into pinned RAM. Both use the same bnb
kernel, so the weights and the per-step losses should match.

Data: --data packs a chat-format jsonl (e.g. tools/datasets/gen_plans.py output) into seq-length blocks;
without it, random tokens. Never point it at a benchmark directory (.EVAL_ONLY).

--max-gpu-gb caps this process's caching allocator (torch.cuda.set_per_process_memory_fraction), so a run
on a shared GPU cannot starve the other jobs. It also turns "fits in X GB" into a reproducible test. The
CUDA context (~0.3-0.5 GB) is outside the cap. Prints one JSON line; --json-out appends it to a file.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def gpu_snapshot() -> dict:
    """nvidia-smi view of the whole card (other processes included)."""
    try:
        used, total, util = (int(x) for x in subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits",
             "-i", "0"], capture_output=True, text=True, timeout=10).stdout.split(","))
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.split()
        return {"used_mib": used, "total_mib": total, "free_mib": total - used, "util_pct": util,
                "other_compute_apps_mib": [int(a) for a in apps]}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


class ContentionSampler:
    """Background nvidia-smi sampler: which other compute processes shared the GPU while we were timing."""

    def __init__(self, every_s: float = 3.0):
        import os
        import threading
        self.me, self.every = os.getpid(), every_s
        self.base = set(self._pids())                 # processes already resident before we started (llama-server)
        self.seen: dict[int, str] = {}
        self.util: list[int] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _pids() -> list[int]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.split()
            return [int(x) for x in out]
        except (OSError, ValueError, subprocess.SubprocessError):
            return []

    def _run(self):
        while not self._stop.wait(self.every):
            for pid in self._pids():
                if pid != self.me and pid not in self.base and pid not in self.seen:
                    try:
                        name = pathlib.Path(open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")[1].decode()).name
                    except (OSError, IndexError):
                        name = "?"
                    self.seen[pid] = name
            snap = gpu_snapshot()
            if snap:
                self.util.append(snap["util_pct"])

    def start(self):
        self._t.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=15)
        return {"other_gpu_jobs_during_timing": sorted(set(self.seen.values())),
                "contended": bool(self.seen), "samples": len(self.util)}


def batches(tok, data: pathlib.Path | None, seq: int, bs: int, n: int, vocab: int, seed: int):
    import random

    import torch
    if data is None:
        g = torch.Generator().manual_seed(seed)
        return [torch.randint(0, vocab, (bs, seq), generator=g) for _ in range(n)]
    rows = [json.loads(ln) for ln in data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    random.Random(seed).shuffle(rows)
    ids: list[int] = []
    for r in rows:
        ids += tok(tok.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False),
                   add_special_tokens=False)["input_ids"]
        if len(ids) >= n * bs * seq:
            break
    if len(ids) < n * bs * seq:
        raise SystemExit(f"--data has only {len(ids)} tokens, need {n * bs * seq}")
    t = torch.tensor(ids[: n * bs * seq]).view(n, bs, seq)
    return list(t)


def load(a, device):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    import stream_offload as SO
    t0 = time.time()
    streamer = None
    if a.mode == "resident":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, quantization_config=q,
                                                     device_map={"": device.index})
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)        # CPU
        if a.cpu_embeddings:
            SO.cpu_input_embeddings(model, device)
        streamer = SO.stream_layers(model, SO.find_decoder_layers(model), prefetch=a.prefetch, device=device,
                                    prepare=lambda layer: SO.quantize_nf4_(layer, device))
    model.config.use_cache = False
    return model, streamer, time.time() - t0


def run(a) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from train_s2 import lm_loss
    device = torch.device("cuda:0")
    rec: dict = {"model": a.model, "mode": a.mode, "prefetch": a.prefetch if a.mode == "streamed" else None,
                 "seq": a.seq, "bs": a.bs, "rank": a.rank, "optim": a.optim, "cpu_embeddings": a.cpu_embeddings,
                 "data": "jsonl" if a.data else "random", "gpu_before": gpu_snapshot(),
                 "device": torch.cuda.get_device_name(0)}
    free, total = torch.cuda.mem_get_info()
    rec["cuda_free_gb_before"] = round(free / 1e9, 2)
    if a.max_gpu_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 1e9 / total), 0)
        rec["max_gpu_gb"] = a.max_gpu_gb
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    data = batches(tok, a.data, a.seq, a.bs, a.warmup + a.steps, len(tok), a.seed)
    stage = "load"
    try:
        model, streamer, load_s = load(a, device)
        rec["load_s"] = round(load_s, 1)
        rec["gb_after_load"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        rec["peak_load_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)   # incl. transformers' warm-up block
        torch.cuda.reset_peak_memory_stats()                     # training peak: every step, warm-up included
        stage = "lora"
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(a.seed)
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none",
                                                 task_type="CAUSAL_LM", target_modules="all-linear"))
        model.train()
        causal = model.base_model.model
        params = [p for p in model.parameters() if p.requires_grad]
        rec["trainable_m"] = round(sum(p.numel() for p in params) / 1e6, 2)
        if a.optim == "paged_adamw8bit":
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr, weight_decay=0.0)
        else:
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        stage = "train"
        losses, times, h2d = [], [], []
        sampler = None
        for s, x in enumerate(data):
            x = x.to(device)
            att = torch.ones_like(x)
            if s == a.warmup:
                torch.cuda.synchronize()
                sampler = ContentionSampler().start()
            b0 = streamer.stats["h2d_bytes"] if streamer else 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss, _ = lm_loss(causal, x, x, att, a.loss_chunk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            losses.append(round(float(loss.detach()), 4))
            if s >= a.warmup:
                times.append(dt)
                h2d.append((streamer.stats["h2d_bytes"] - b0) if streamer else 0)
        rec["contention"] = sampler.stop() if sampler else None
    except torch.OutOfMemoryError as e:
        rec.update({"oom": True, "oom_stage": stage, "error": str(e).splitlines()[0][:200],
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)})
        return rec
    times.sort()
    med = times[len(times) // 2]
    mean = sum(times) / len(times)
    rec.update({
        "oom": False, "steps": a.steps, "warmup": a.warmup,
        "step_s_median": round(med, 3), "step_s_mean": round(mean, 3),
        "tok_s": round(a.bs * a.seq / mean, 1),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        "loss_first": losses[0], "loss_warm": losses[a.warmup], "loss_last": losses[-1],
        "losses": losses if a.all_losses else None, "gpu_after": gpu_snapshot()})
    if streamer:
        gb_step = sum(h2d) / len(h2d) / 1e9
        rec.update({"stream": streamer.summary(), "h2d_gb_per_step": round(gb_step, 3),
                    "h2d_gbs_effective_needed": round(gb_step / mean, 2)})
    return rec


def check(a) -> dict:
    """Same real model, NF4-quantised the same way, resident vs streamed in one process: compare the loss and
    every LoRA gradient on one batch. The resident model is run twice to show its own run-to-run noise floor."""
    import copy

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import stream_offload as SO
    from train_s2 import lm_loss
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(a.model)
    x = batches(tok, a.data, a.seq, a.bs, 1, len(tok), a.seed)[0].to(device)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    cpu = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn)
    cpu.config.use_cache = False
    res, st = copy.deepcopy(cpu), cpu
    for layer in SO.find_decoder_layers(res):
        SO.quantize_nf4_(layer, device)
    res.to(device)
    streamer = SO.stream_layers(st, SO.find_decoder_layers(st), prefetch=a.prefetch, device=device,
                                prepare=lambda layer: SO.quantize_nf4_(layer, device))
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear",
                      init_lora_weights=False)       # random A and B, so every gradient is non-trivial
    out = {}
    for name, m in (("resident", res), ("streamed", st)):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
        torch.manual_seed(a.seed)
        pm = get_peft_model(m, lcfg)
        pm.train()
        runs = []
        for _ in range(2 if name == "resident" else 1):
            loss, _ = lm_loss(pm.base_model.model, x, x, torch.ones_like(x), a.loss_chunk)
            loss.backward()
            runs.append((float(loss.detach()), {k: p.grad.float().clone() for k, p in pm.named_parameters()
                                                if p.requires_grad}))
            pm.zero_grad(set_to_none=True)
        out[name] = runs

    def diff(g1, g2):
        rel = sorted(((g1[k] - g2[k]).norm() / (g1[k].norm() + 1e-30)).item() for k in g1)
        exact = sum(torch.equal(g1[k], g2[k]) for k in g1)
        return {"max_rel_l2": round(rel[-1], 6), "median_rel_l2": round(rel[len(rel) // 2], 6),
                "bitwise_equal_tensors": exact}

    (l0, g0), (l1, g1) = out["resident"]
    ls, gs = out["streamed"][0]
    return {"check": True, "model": a.model, "seq": a.seq, "prefetch": a.prefetch, "lora_tensors": len(g0),
            "deterministic": a.deterministic, "attn": a.attn, "loss_resident": [l0, l1], "loss_streamed": ls,
            "resident_vs_resident": diff(g0, g1), "resident_vs_streamed": diff(g0, gs),
            "stream": streamer.summary(), "gpu_before": gpu_snapshot()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mode", choices=("resident", "streamed"), default="streamed")
    ap.add_argument("--prefetch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--optim", choices=("adamw", "paged_adamw8bit"), default="adamw")
    ap.add_argument("--loss-chunk", type=int, default=256)
    ap.add_argument("--data", type=pathlib.Path, default=None,
                    help="chat-format jsonl to pack (default: random tokens)")
    ap.add_argument("--cpu-embeddings", action="store_true", help="streamed mode: input embedding table in host RAM")
    ap.add_argument("--max-gpu-gb", type=float, default=0.0, help="cap this process's allocator at this many GB")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--all-losses", action="store_true")
    ap.add_argument("--pcie", action="store_true", help="only measure pinned vs pageable H2D/D2H bandwidth")
    ap.add_argument("--check", action="store_true",
                    help="resident vs streamed loss + LoRA gradients on one batch, in one process (both must fit)")
    ap.add_argument("--deterministic", action="store_true", help="--check: torch deterministic algorithms")
    ap.add_argument("--attn", default="sdpa", help="--check: attn_implementation (sdpa, eager)")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    if a.deterministic:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    if a.pcie:
        import stream_offload as SO
        rec = {"pcie": True, "device": torch.cuda.get_device_name(0), "gpu_before": gpu_snapshot()}
        for mb in (16, 64, 256, 1024):
            rec[f"{mb}MB"] = SO.h2d_bandwidth(mb * 2**20, iters=10 if mb <= 256 else 4)
    elif a.check:
        rec = check(a)
    else:
        rec = run(a)
    line = json.dumps(rec)
    print(line, flush=True)
    if a.json_out:
        with a.json_out.open("a") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
