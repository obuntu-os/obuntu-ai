#!/usr/bin/env python3
"""Benchmark train_s2-style LoRA steps with and without Liger fused kernels / FlashAttention-2.

    CUDA_VISIBLE_DEVICES=0 python tools/training/bench/bench_fused_kernels.py --base Qwen/Qwen3-0.6B

Runs four configurations, each in its own process (Liger patches module-level functions, and every run needs
its own peak-memory counter): baseline (sdpa + chunked CE), liger, fa2, both. Each does WARMUP + STEPS LoRA
optimizer steps on the same synthetic batches with the same seeds and reports tokens/s, peak
torch.cuda.max_memory_allocated and the per-step loss, then the driver prints a Markdown table and the loss
parity between configurations. The loss goes through train_s2.lm_loss, i.e. the real code path.

The synthetic task is learnable (each token is a fixed function of the previous one plus noise), so the loss
falls during the run and parity is checked along a real trajectory.

Needs C headers for Triton (Python.h): export C_INCLUDE_PATH=<dir with python3.X/Python.h> if the system has none.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve()
TRAINING = HERE.parents[1]
CONFIGS = {"baseline": ("sdpa", "off"), "liger": ("sdpa", "auto"), "fa2": ("flash_attention_2", "off"),
           "both": ("flash_attention_2", "auto"),
           # ablations: only the Liger elementwise kernels (RMSNorm, RoPE, SwiGLU) / only fused-linear-CE
           "liger_norm": ("sdpa", "norm"), "liger_flce": ("sdpa", "flce")}


def make_batches(n: int, bs: int, seq: int, prompt: int, vocab: int, seed: int):
    import torch
    g = torch.Generator().manual_seed(seed)
    lo, span = 1000, 997                                            # a slice of ordinary vocabulary ids
    out = []
    for _ in range(n):
        x = torch.empty(bs, seq, dtype=torch.long)
        x[:, 0] = torch.randint(0, span, (bs,), generator=g)
        for t in range(1, seq):
            nxt = (x[:, t - 1] * 31 + 7) % span
            noise = torch.rand(bs, generator=g) < 0.05
            x[:, t] = torch.where(noise, torch.randint(0, span, (bs,), generator=g), nxt)
        x = (x + lo).clamp(max=vocab - 1)
        y = x.clone()
        y[:, :prompt] = -100                                        # the "prompt" is masked, the "answer" is learnt
        att = torch.ones_like(x)
        for r in range(1, bs, 2):                                   # right padding on every other row (variable length)
            cut = seq - 16 * r
            att[r, cut:] = 0
            y[r, cut:] = -100
        out.append((x, y, att))
    return out


def run_one(a) -> dict:
    sys.path.insert(0, str(TRAINING))
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    import fused_kernels as FK
    import train_s2

    attn, fused = CONFIGS[a.config]
    torch.manual_seed(7)
    model, impl = FK.load_pretrained(AutoModelForCausalLM, a.base, attn, dtype=torch.bfloat16, device_map={"": 0})
    if impl != attn:
        raise SystemExit(f"requested attn {attn} but got {impl}")
    if fused == "off":
        rep = FK.KernelReport(reason="off")
    else:
        rep = FK.apply_fused_kernels(model, rms_norm=fused != "flce", rope=fused != "flce", swiglu=fused != "flce",
                                     fused_linear_cross_entropy=fused != "norm")
    if fused != "off" and not rep.active:
        raise SystemExit(f"fused kernels requested but not applied: {rep.reason}")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM", target_modules="all-linear"))
    model.train()
    causal = model.base_model.model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    total = a.warmup + a.steps
    data = make_batches(total, a.bs, a.seq, a.prompt, model.config.vocab_size, seed=1)
    torch.manual_seed(11)                                           # LoRA dropout stream identical across configs
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses, t_start, tokens = [], None, 0
    for i, (x, y, att) in enumerate(data):
        if i == a.warmup:
            torch.cuda.synchronize()
            t_start, tokens = time.perf_counter(), 0
        x, y, att = x.cuda(), y.cuda(), att.cuda()
        loss, _ = train_s2.lm_loss(causal, x, y, att, a.loss_chunk, rep.flce)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        tokens += int(att.sum())
    torch.cuda.synchronize()
    secs = time.perf_counter() - t_start
    return {"config": a.config, "attn": impl, "fused": rep.as_dict(), "steps": a.steps, "seconds": round(secs, 2),
            "tok_s": round(tokens / secs), "step_ms": round(1000 * secs / a.steps, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3), "losses": losses,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--config", choices=list(CONFIGS), help="(internal) run a single configuration")
    ap.add_argument("--only", default="baseline,liger,fa2,both", help="comma list of configurations for the driver")
    ap.add_argument("--rounds", type=int, default=1, help="repeat the whole sweep (reverse order on even rounds)")
    ap.add_argument("--no-lock", action="store_true", help="do not take ~/obuntu-models/gpu.lock around each run")
    ap.add_argument("--retries", type=int, default=3, help="re-runs after a CUDA OOM caused by other GPU tenants")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--prompt", type=int, default=700, help="masked prefix length; the rest is the answer")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--loss-chunk", type=int, default=256, help="baseline CE chunk (train_s2 default)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="write the raw results (json)")
    a = ap.parse_args(argv)
    if a.config:
        print("RESULT " + json.dumps(run_one(a)), flush=True)
        return 0

    names = [c for c in a.only.split(",") if c]
    results: dict[str, list[dict]] = {n: [] for n in names}
    for rnd in range(a.rounds):
        for n in (names if rnd % 2 == 0 else names[::-1]):
            cmd = [sys.executable, str(HERE), "--config", n, "--base", a.base, "--warmup", str(a.warmup),
                   "--steps", str(a.steps), "--bs", str(a.bs), "--seq", str(a.seq), "--prompt", str(a.prompt),
                   "--lr", str(a.lr), "--loss-chunk", str(a.loss_chunk)]
            print(f"== round {rnd + 1} {n}", flush=True)
            lock = pathlib.Path(os.environ.get("OBUNTU_GPU_LOCK", "~/obuntu-models/gpu.lock")).expanduser()
            if lock.exists() and not a.no_lock:             # repo convention: take turns on the shared GPU
                cmd = ["flock", str(lock)] + cmd
            env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            for attempt in range(a.retries + 1):             # the GPU is shared: another job can hold the memory for a while
                p = subprocess.run(cmd, capture_output=True, text=True, env=env)
                line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
                if line or "out of memory" not in p.stderr:
                    break
                print(f"   CUDA OOM (shared GPU), retry {attempt + 1}/{a.retries} in 20 s", flush=True)
                time.sleep(20)
            if p.returncode or not line:
                print(f"   FAILED rc={p.returncode}: {(p.stderr or p.stdout)[-600:]}", flush=True)
                continue
            r = json.loads(line[7:])
            results[n].append(r)
            print(f"   {r['tok_s']} tok/s, {r['step_ms']} ms/step, peak {r['peak_gb']} GiB, "
                  f"loss {r['losses'][0]:.3f} -> {r['losses'][-1]:.3f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(results))
    report(results, a)
    return 0


def report(results: dict[str, list[dict]], a) -> None:
    ok = {n: rs for n, rs in results.items() if rs}
    if not ok:
        return
    base = ok.get("baseline", [None])[0]
    print(f"\n| config | attn | fused | tok/s (best / each round) | ms/step | peak GiB | vs baseline |\n|---|---|---|---|---|---|---|")
    for n, rs in ok.items():
        best = max(rs, key=lambda r: r["tok_s"])
        b = max(ok["baseline"], key=lambda r: r["tok_s"]) if "baseline" in ok else None
        rel = f"{best['tok_s'] / b['tok_s']:.2f}x" if b else "-"
        fused = "+".join(best["fused"]["applied"] + (["flce"] if best["fused"]["fused_linear_ce"] else [])) or "-"
        print(f"| {n} | {best['attn']} | {fused} | {best['tok_s']} ({', '.join(str(r['tok_s']) for r in rs)}) | "
              f"{best['step_ms']} | {best['peak_gb']} | {rel} |")
    if base:
        print("\nLoss parity vs baseline over the first %d steps (warmup included):" % (a.warmup + a.steps))
        n_steps = a.warmup + a.steps
        for n, rs in ok.items():
            if n == "baseline":
                continue
            l0, l1 = base["losses"][:n_steps], rs[0]["losses"][:n_steps]
            d = [abs(x - y) for x, y in zip(l0, l1)]
            rel = [abs(x - y) / max(abs(x), 1e-6) for x, y in zip(l0, l1)]
            print(f"- {n}: mean |dloss| {sum(d) / len(d):.4f}, max |dloss| {max(d):.4f}, max rel {max(rel):.3%}; "
                  f"step 1 {l1[0]:.4f} vs {l0[0]:.4f}; final {l1[-1]:.4f} vs {l0[-1]:.4f}")


if __name__ == "__main__":
    sys.exit(main())
