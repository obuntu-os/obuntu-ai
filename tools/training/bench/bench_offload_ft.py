#!/usr/bin/env python3
"""Benchmark offload_ft (block-coordinate full fine-tuning with streamed weights) against resident baselines.

    python tools/training/bench/bench_offload_ft.py --model Qwen/Qwen3-4B --mode offload --out r.json
    python tools/training/bench/bench_offload_ft.py --model Qwen/Qwen3-0.6B --mode plain --plain-opt adamw8bit
    python tools/training/bench/bench_offload_ft.py --model Qwen/Qwen3-0.6B --mode lora
    python tools/training/bench/bench_offload_ft.py --report a.json b.json ...     # Markdown table

One run per process (each needs its own peak-memory counters). Modes:

  offload   offload_ft.OffloadFT. `--resident-layers 999 --head resident` gives the same algorithm with every
            layer on the GPU (no streaming): the like-for-like baseline for the streaming itself.
  plain     ordinary full fine-tuning: every parameter trainable, fp32 master weights on the GPU, bf16
            autocast, AdamW (fused) or 8-bit AdamW, non-reentrant gradient checkpointing, answer-only chunked CE.
  lora      LoRA r32 on all linear layers of a bf16 base (or an NF4 base with --nf4), the quality reference.

Data, the same batches and seeds for every mode:

  default       a synthetic, learnable token task (each token is a fixed function of the previous one plus 5%
                noise; the prompt part is masked). The loss falls towards a floor of ~0.54 nats. It is pure
                memorisation of something the model has never seen: the hardest case for training one block
                at a time, and not a measure of downstream quality.
  --data DIR    chat-format instruction data: DIR/plans_train.jsonl and DIR/plans_dev.jsonl as written by
                tools/datasets/gen_plans.py (the synthetic planner data S2 is trained on). The prompt is masked,
                the answer is learnt (train_s2.encode); the held-out loss uses the dev split (template
                families that are not in train). Refuses a directory marked .EVAL_ONLY.

Reported: peak torch.cuda.max_memory_allocated / max_memory_reserved, the free GPU memory seen before the
run (nvidia-smi), tokens/s over the timed steps, peak host RSS, the training loss (mean of the last 20
steps) and a held-out loss on fixed batches before and after. The process takes the shared GPU lock
(~/obuntu-models/gpu.lock, the repo's flock convention) unless --no-lock. On a machine with little free RAM
run it under a memory cap, e.g. `systemd-run --user -p MemoryMax=24G -p MemorySwapMax=0 ...`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import resource
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve()
TRAINING = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TRAINING))


def gpu_memory_mib() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total",
                              "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=10)
        used, free, total = (int(v) for v in out.stdout.strip().split(","))
        return {"used": used, "free": free, "total": total}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def rss_gb() -> dict:
    """Resident host memory in GiB. `file` is file-backed (the mmap'd checkpoint while it is being copied into
    pinned buffers: page cache, reclaimable); `anon` + `shmem` is what the run really holds."""
    keys = {"VmRSS": "rss", "RssAnon": "anon", "RssFile": "file", "RssShmem": "shmem", "VmHWM": "peak"}
    out = {}
    with open("/proc/self/status", encoding="utf-8") as f:
        for ln in f:
            k, _, v = ln.partition(":")
            if k in keys:
                out[keys[k]] = round(int(v.split()[0]) / 2**20, 2)
    return out


def take_lock(a):
    lock = pathlib.Path(os.environ.get("OBUNTU_GPU_LOCK", "~/obuntu-models/gpu.lock")).expanduser()
    if a.no_lock or not lock.exists():
        return None
    import fcntl
    fh = open(lock, "a")                                  # noqa: SIM115 - held for the life of the process
    t0 = time.time()
    fcntl.flock(fh, fcntl.LOCK_EX)
    print(f"gpu lock acquired after {time.time() - t0:.0f} s", flush=True)
    return fh


def chat_batches(a, torch):
    """(train batches, held-out batches) from gen_plans output, length-bucketed like train_s2."""
    import random
    import offload_ft
    import train_s2
    from transformers import AutoTokenizer
    offload_ft._refuse_eval_only(a.data)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    cpu = torch.device("cpu")

    def rows_of(name: str, limit: int) -> list:
        rows = []
        with open(a.data / name, encoding="utf-8") as f:
            for ln in f:
                r = train_s2.encode(tok, json.loads(ln)["messages"], a.seq)
                if r:
                    rows.append(r)
                if len(rows) >= limit:
                    break
        return rows

    def batches(rows, rng) -> list:
        return [train_s2.collate(rows, ids, pad, cpu)[:3] for ids in train_s2.make_batches(rows, a.bs * a.seq, a.bs, rng)]

    need = a.warmup + a.steps
    train = rows_of("plans_train.jsonl", max(256, need * a.bs))
    out, epoch = [], 0
    while len(out) < need:
        out += batches(train, random.Random(1 + epoch))
        epoch += 1
    held = batches(rows_of("plans_dev.jsonl", 4 * a.eval_batches * a.bs), random.Random(2))[: a.eval_batches]
    return out[:need], held


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


class Meter:
    """Times the steps after the warm-up; one synchronize per `every` steps, so the run stays asynchronous."""

    def __init__(self, torch, warmup: int, every: int) -> None:
        self.torch, self.warmup, self.every = torch, warmup, max(1, every)
        self.losses, self.spans, self.tokens, self.tok_last = [], [], 0, 0
        self.t0 = self.t_last = time.perf_counter()       # reset when the warm-up ends

    def step(self, i: int, loss, tokens: int, tag: str = "") -> None:
        self.losses.append(loss.detach().float())
        if i + 1 == self.warmup:
            self.torch.cuda.synchronize()
            self.t0 = self.t_last = time.perf_counter()
            self.tokens = self.tok_last = 0
            return
        if i < self.warmup:
            return
        self.tokens += tokens
        if (i + 1 - self.warmup) % self.every == 0:
            self.torch.cuda.synchronize()
            now = time.perf_counter()
            self.spans.append({"tag": tag, "s": round(now - self.t_last, 3), "tokens": self.tokens - self.tok_last})
            self.t_last, self.tok_last = now, self.tokens

    def result(self, steps: int) -> dict:
        self.torch.cuda.synchronize()
        secs = time.perf_counter() - self.t0
        losses = [round(v, 4) for v in self.torch.stack(self.losses).tolist()]
        tail = losses[-20:]
        return {"seconds": round(secs, 1), "tok_s": round(self.tokens / secs), "step_ms": round(1000 * secs / steps),
                "loss_first": losses[0], "loss_last20": round(sum(tail) / len(tail), 4), "losses": losses,
                "spans": self.spans,
                "peak_alloc_gb": round(self.torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gb": round(self.torch.cuda.max_memory_reserved() / 2**30, 3)}


def run_offload(a, data, held_out) -> dict:
    import torch
    import offload_ft as O
    cfg = O.OffloadConfig(block_steps=a.block_steps, order=a.order, granularity=a.granularity, stripes=a.stripes,
                          optimizer=a.optimizer,
                          train_embeddings=a.train_embeddings, stream_buffers=a.stream_buffers,
                          resident_layers=a.resident_layers, head=a.head, ce_chunk=a.loss_chunk, lr=a.lr,
                          master_bits=a.master_bits, writeback=a.writeback, seed=a.seed)
    t0 = time.perf_counter()
    eng = O.OffloadFT.from_pretrained(a.model, cfg)
    load_s = time.perf_counter() - t0
    params = n_params(eng.model)
    rep = eng.memory_report()
    rss_loaded = rss_gb()
    print(json.dumps({"loaded_s": round(load_s, 1), "rss_gb": rss_loaded, **rep}), flush=True)
    ev0 = float(torch.stack([eng.loss(*b)[0] for b in held_out]).mean()) if held_out else None
    torch.cuda.reset_peak_memory_stats()
    meter = Meter(torch, a.warmup, a.block_steps)
    blocks = []
    for i, (x, y, att) in enumerate(data):
        blk = eng.active_block
        if not blocks or blocks[-1][0] != blk.name:
            blocks.append([blk.name, blk.layer, blk.numel, 0])
        blocks[-1][3] += 1
        loss, _ = eng.forward_backward(x, y, att)
        eng.step(lr=a.lr * min(1.0, (eng.block_step + 1) / max(1, a.block_warmup)))
        meter.step(i, loss, int(att.sum()), tag=blk.name)
        if a.log_every and (i + 1) % a.log_every == 0:
            print(f"step {i + 1} block {blk.name} loss {float(loss):.4f} "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    out = meter.result(a.steps)
    ev1 = float(torch.stack([eng.loss(*b)[0] for b in held_out]).mean()) if held_out else None
    trainable = sum(b.numel for b in eng.blocks)
    return {**out, "params": params, "trainable_params": trainable, "n_blocks": len(eng.blocks),
            "largest_block": max(b.numel for b in eng.blocks), "blocks": blocks, "eval_before": ev0, "eval_after": ev1,
            "load_s": round(load_s, 1), "rss_after_load": rss_loaded, "stream": eng.stream_stats(), "stats": eng.stats,
            "memory_report": eng.memory_report(), "config": {k: getattr(cfg, k) for k in vars(cfg)}}


def run_resident(a, data, held_out) -> dict:
    """plain full fine-tuning, or LoRA, with the model on the GPU and HF gradient checkpointing."""
    import torch
    from transformers import AutoModelForCausalLM
    import train_s2

    lora = a.mode == "lora"
    kw = {"device_map": {"": 0}}
    if lora and a.nf4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw["dtype"] = torch.bfloat16 if lora else torch.float32     # plain: fp32 master weights
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    load_s = time.perf_counter() - t0
    params = n_params(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if lora:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, bias="none",
                                                 task_type="CAUSAL_LM", target_modules="all-linear"))
        causal = model.base_model.model
    else:
        causal = model
    model.train()
    train = [p for p in model.parameters() if p.requires_grad]
    if not lora and a.plain_opt == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(train, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(train, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)

    def loss_of(x, y, att):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return train_s2.lm_loss(causal, x.cuda(), y.cuda(), att.cuda(), a.loss_chunk)[0]

    def evaluate():
        if not held_out:
            return None
        model.eval()
        with torch.no_grad():
            v = float(torch.stack([loss_of(*b).float() for b in held_out]).mean())
        model.train()
        return v

    ev0 = evaluate()
    torch.cuda.reset_peak_memory_stats()
    meter = Meter(torch, a.warmup, a.block_steps)
    for i, (x, y, att) in enumerate(data):
        loss = loss_of(x, y, att)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        meter.step(i, loss, int(att.sum()))
        if a.log_every and (i + 1) % a.log_every == 0:
            print(f"step {i + 1} loss {float(loss):.4f} peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    out = meter.result(a.steps)
    return {**out, "params": params, "trainable_params": sum(p.numel() for p in train), "eval_before": ev0,
            "eval_after": evaluate(), "load_s": round(load_s, 1)}


def report(paths) -> None:
    rows = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    print("| model | params | method | trainable | free GPU MiB | peak alloc GiB | peak reserved GiB | host RSS GiB | "
          "tok/s | train loss (last 20) | held-out before -> after |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("error"):
            print(f"| {r['model']} | - | {r['label']} | - | {r.get('gpu_before', {}).get('free', '-')} | "
                  f"**{r['error']}** | - | - | - | - | - |")
            continue
        ev = f"{r['eval_before']:.3f} -> {r['eval_after']:.3f}" if r.get("eval_after") is not None else "-"
        print(f"| {r['model']} | {r['params'] / 1e9:.2f}B | {r['label']} | {r['trainable_params'] / 1e6:.0f}M | "
              f"{r['gpu_before'].get('free', '-')} | {r['peak_alloc_gb']} | {r['peak_reserved_gb']} | {r['rss_peak_gb']} | "
              f"{r['tok_s']} | {r['loss_last20']} | {ev} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", nargs="+", help="print a Markdown table from result files and exit")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mode", choices=["offload", "plain", "lora"], default="offload")
    ap.add_argument("--label", default=None, help="row label for the report")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--no-lock", action="store_true", help="do not take ~/obuntu-models/gpu.lock")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--prompt", type=int, default=512, help="masked prefix length; the rest is the answer")
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--data", type=pathlib.Path, default=None,
                    help="gen_plans output dir (chat jsonl); default: the synthetic token task. --seq is then the "
                         "maximum row length and --bs the rows per micro-batch")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--loss-chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=0, help="print the loss every N steps (forces a GPU sync)")
    # offload
    ap.add_argument("--block-steps", type=int, default=10)
    ap.add_argument("--block-warmup", type=int, default=0, help="linear LR ramp over the first N steps of each block")
    ap.add_argument("--order", default="random")
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--stripes", type=int, default=0)
    ap.add_argument("--optimizer", default="adamw")
    ap.add_argument("--train-embeddings", action="store_true")
    ap.add_argument("--stream-buffers", type=int, default=2)
    ap.add_argument("--resident-layers", type=int, default=0)
    ap.add_argument("--head", default="resident")
    ap.add_argument("--master-bits", type=int, default=32)
    ap.add_argument("--writeback", default="nearest")
    # plain / lora
    ap.add_argument("--plain-opt", choices=["adamw", "adamw8bit"], default="adamw")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--nf4", action="store_true", help="lora: 4-bit NF4 base (QLoRA)")
    a = ap.parse_args(argv)
    if a.report:
        report(a.report)
        return 0

    lock = take_lock(a)                                   # noqa: F841 - released when the process exits
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from bench_fused_kernels import make_batches
    from transformers import AutoConfig

    label = a.label or (a.mode if a.mode != "plain" else f"plain {a.plain_opt}")
    base = {"model": a.model, "mode": a.mode, "label": label, "gpu_before": gpu_memory_mib(),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "bs": a.bs, "seq": a.seq,
            "prompt": a.prompt, "steps": a.steps, "warmup": a.warmup, "lr": a.lr, "data": str(a.data or "synthetic"),
            "args": {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(a).items()}}
    print(json.dumps({k: base[k] for k in ("model", "label", "gpu_before")}), flush=True)
    torch.manual_seed(7)
    if a.data:
        data, held_out = chat_batches(a, torch)
    else:
        vocab = AutoConfig.from_pretrained(a.model).vocab_size
        data = make_batches(a.warmup + a.steps, a.bs, a.seq, a.prompt, vocab, seed=1)
        held_out = make_batches(a.eval_batches, a.bs, a.seq, a.prompt, vocab, seed=2)
    base["tokens_per_batch"] = round(sum(int(att.sum()) for _, _, att in data) / len(data))
    base["targets_per_batch"] = round(sum(int((y[:, 1:] != -100).sum()) for _, y, _ in data) / len(data))
    try:
        res = run_offload(a, data, held_out) if a.mode == "offload" else run_resident(a, data, held_out)
    except RuntimeError as e:
        # cuBLAS reports an exhausted GPU as CUBLAS_STATUS_ALLOC_FAILED / NOT_SUPPORTED instead of a torch OOM
        oom = isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e)
        if not oom and "CUBLAS_STATUS" not in str(e):
            raise
        res = {"error": "CUDA out of memory" if oom else "cuBLAS failed with the GPU nearly full",
               "detail": str(e)[:300], "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    res = {**base, **res, "rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
           "rss_end": rss_gb(), "gpu_after": gpu_memory_mib()}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res))
    print("RESULT " + json.dumps({k: v for k, v in res.items() if k not in ("losses", "spans", "blocks", "args")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
