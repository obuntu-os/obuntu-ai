#!/usr/bin/env python3
"""Train Obuntu's S2 on-device planner: a small LLM that writes the Pilot planner's step plans offline.

    export CUDA_VISIBLE_DEVICES=0
    python3 tools/datasets/gen_plans.py --out /root/obuntu-models/s2-data --n 20000
    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/train_s2.py \
        --data /root/obuntu-models/s2-data --base /root/obuntu-models/base/Qwen3.5-2B \
        --out /root/obuntu-models/s2 [--max-train 6000] [--epochs 1] [--budget-min 100]

What it learns: computer/planner.py SYSTEM_PROMPT + "Goal: ..." -> {"steps": [...]} (PLAN_SCHEMA), the
exact prompt the runtime sends, so S2 can replace the cloud call in planner.make_plan unchanged.

Recipe (docs/models/obuntu-s2.md):
- bf16 LoRA (r=16, alpha=32, all linear layers of the text model), no 4-bit (Unsloth advises against
  4-bit training for Qwen3.5), gradient checkpointing; fits the 8 GB RTX 2000 Ada.
- Thinking is disabled in the chat template (enable_thinking=False -> empty <think></think>), the
  same way the runtime must call it.
- Loss only on assistant tokens (the JSON plan + <|im_end|>). Logits are computed only at those
  positions: Qwen3.5's 248k vocabulary would otherwise need ~1 GB of fp32 logits per 1k tokens.
- Data: round 1 = gen_plans train split only; round 2 = --train-file from build_s2_mix.py (real
  datasets converted to plans + When2Call + a small tool-call mix + gen_plans as the Obuntu layer).
  Dev loss always uses gen_plans dev families (never trained on).
- Device: the NVIDIA card only (CUDA_VISIBLE_DEVICES=0, name checked); never the Intel iGPU.

Resume: --resume OUT/checkpoint-N continues a stopped run with the same arguments (same seed -> same
batch order): loads the LoRA weights, skips the first N optimizer steps' batches, fast-forwards the LR
schedule, and restores optimizer.pt when the checkpoint has one (older checkpoints: fresh moments).

Bigger bases than VRAM (opt-in, default unchanged): --qlora loads the base as NF4 (double quant, bf16 compute).
--stream-layers keeps the frozen base decoder layers in pinned host RAM and streams each one to the GPU a layer
ahead of use (stream_offload.py; --stream-prefetch layers ahead). The model is then loaded on the CPU and, with
--qlora, quantised one layer at a time on the GPU. LoRA weights, embeddings and lm_head stay on the GPU.

Outputs (--out): adapter/ (PEFT LoRA, the shipped training artefact), checkpoint-*/ (periodic),
train_log.jsonl, metrics.json. Then eval_s2.py (quality vs base) and export_s2.py (merge + GGUF).

Qwen3.5's Gated-DeltaNet layers need flash-linear-attention (Triton) to train at a useful speed;
Triton compiles a small C helper and needs Python.h. If python3.x-dev is not installed, extract it
locally (no system install) and point --py-include at it (see s2-requirements.txt).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gpu_meter import RunningMean, fused_adamw_kwargs  # noqa: E402


def pick_device(want: str):
    import torch
    if want == "cpu":
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise SystemExit("set CUDA_VISIBLE_DEVICES=0 (the NVIDIA card) or use --device cpu")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; use --device cpu")
    name = torch.cuda.get_device_name(0)
    if "NVIDIA" not in name.upper() and "RTX" not in name.upper():
        raise SystemExit(f"refusing non-NVIDIA device {name!r}")
    return torch.device("cuda:0")


def set_py_include(path: str | None) -> None:
    """Triton builds a tiny C launcher at first use and needs Python.h; allow a local header copy."""
    if not path:
        return
    p = pathlib.Path(path)
    inc = [p / f"python{sys.version_info.major}.{sys.version_info.minor}", p]
    old = os.environ.get("C_INCLUDE_PATH", "")
    os.environ["C_INCLUDE_PATH"] = ":".join([str(x) for x in inc] + ([old] if old else []))


def read_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def encode(tok, messages: list[dict[str, str]], max_len: int) -> dict[str, list[int]] | None:
    """Prompt (system + user, generation prompt, thinking off) is masked; the assistant JSON + end token is learnt."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    target = messages[-1]["content"] + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids}


def make_batches(rows: list[dict[str, list[int]]], max_tokens: int, max_bs: int, rng: random.Random | None):
    """Length-bucketed batches (little padding), shuffled batch order."""
    idx = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    out, cur, cur_max = [], [], 0
    for i in idx:
        n = len(rows[i]["input_ids"])
        if cur and (len(cur) >= max_bs or max(cur_max, n) * (len(cur) + 1) > max_tokens):
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def collate(rows, ids, pad_id, device):
    """Build one right-padded batch on the CPU and copy it to ``device`` (pinned + non_blocking on CUDA).

    Returns ``(x, y, att, sel, n_real)``. ``n_real`` (real tokens) and ``sel`` (flat positions in x.view(-1)
    whose next token is a loss target, in row-major order) are computed here from the known lengths and
    labels, so the training loop needs no ``att.sum()`` / boolean-mask host syncs.
    """
    import numpy as np
    import torch
    L = max(len(rows[i]["input_ids"]) for i in ids)
    x = np.full((len(ids), L), pad_id, dtype=np.int64)
    y = np.full((len(ids), L), -100, dtype=np.int64)
    att = np.zeros((len(ids), L), dtype=np.int64)
    n_real = 0
    for r, i in enumerate(ids):          # right padding: pads come after every real token
        n = len(rows[i]["input_ids"])
        x[r, :n] = rows[i]["input_ids"]
        y[r, :n] = rows[i]["labels"]
        att[r, :n] = 1
        n_real += n
    sel = np.flatnonzero((y[:, 1:] != -100).reshape(-1) if L > 1 else np.zeros(0, bool))
    # position k of the (B, L-1) grid is hidden-state row (k // (L-1)) * L + k % (L-1) of the (B, L) grid
    sel = (sel // max(1, L - 1)) * L + sel % max(1, L - 1)
    ts = [torch.from_numpy(v) for v in (x, y, att, sel.astype(np.int64))]
    if device.type == "cuda":
        ts = [t.pin_memory().to(device, non_blocking=True) for t in ts]
    else:
        ts = [t.to(device) for t in ts]
    return (*ts, n_real)


def gpu_util() -> int | None:
    """NVIDIA utilisation % for the progress log (nvidia-smi, the card behind CUDA_VISIBLE_DEVICES=0)."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                              "-i", "0"], capture_output=True, text=True, timeout=5).stdout.split(",")
        return int(out[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _ce_chunk(head, hs, tgt):
    import torch.nn.functional as F
    return F.cross_entropy(head(hs).float(), tgt, reduction="sum")


def lm_loss(causal_lm, x, y, att, chunk: int = 0, sel=None, flce: bool = False):
    """Next-token CE on assistant positions only; lm_head runs only where the loss is taken.

    sel: optional precomputed flat hidden-state positions of the loss targets (see ``collate``); with it
    there is no boolean-mask indexing or ``int(mask.sum())`` and so no host-device sync.
    flce: Liger fused-linear-cross-entropy over those positions (no logits tensor, no lm_head recompute in
    backward; `chunk` is then unused). Otherwise:
    chunk > 0: lm_head + CE run over `chunk` positions at a time under activation checkpointing, so the
    fp32 logits (248k vocabulary: ~1 GB per 1k positions) never exist for the whole micro-batch at once.
    """
    import torch
    h = causal_lm.model(input_ids=x, attention_mask=att).last_hidden_state
    if sel is not None:
        hs = h.reshape(-1, h.shape[-1]).index_select(0, sel)
        t = y.reshape(-1).index_select(0, sel + 1)
        n = sel.numel()
    else:
        tgt = y[:, 1:]
        mask = tgt != -100
        hs = h[:, :-1][mask]
        t = tgt[mask]
        n = int(mask.sum())
    if flce:
        from fused_kernels import fused_linear_ce
        return fused_linear_ce(hs, causal_lm.lm_head.weight, t, reduction="sum") / max(1, n), n
    if chunk <= 0 or n <= chunk or not torch.is_grad_enabled():
        if chunk > 0 and n > chunk:          # no_grad (dev loss): chunk without checkpointing
            tot = sum(_ce_chunk(causal_lm.lm_head, hs[i:i + chunk], t[i:i + chunk]) for i in range(0, n, chunk))
            return tot / max(1, n), n
        return _ce_chunk(causal_lm.lm_head, hs, t) / max(1, n), n
    from torch.utils.checkpoint import checkpoint
    tot = sum(checkpoint(_ce_chunk, causal_lm.lm_head, hs[i:i + chunk], t[i:i + chunk], use_reentrant=False)
              for i in range(0, n, chunk))
    return tot / n, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True, help="gen_plans output dir (plans_{train,dev,test}.jsonl)")
    ap.add_argument("--base", required=True, help="local HF model dir (Qwen3.5-2B)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-file", type=pathlib.Path, default=None,
                    help="chat-format jsonl to train on instead of DATA/plans_train.jsonl (e.g. the build_s2_mix.py mix)")
    ap.add_argument("--max-train", type=int, default=0, help="subsample the train split (0 = all)")
    ap.add_argument("--dev-rows", type=int, default=200)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=6000, help="tokens per micro-batch (padded)")
    ap.add_argument("--max-bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--budget-min", type=float, default=100.0, help="stop training after this many minutes")
    ap.add_argument("--eval-every", type=int, default=150, help="optimizer steps between dev loss + checkpoint")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--py-include", default="/root/obuntu-models/pyhdr/root/usr/include",
                    help="dir holding pythonX.Y/Python.h for Triton (empty = system headers)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--loss-chunk", type=int, default=256,
                    help="positions per lm_head/CE chunk (checkpointed; 0 = whole micro-batch at once)")
    ap.add_argument("--attn", choices=("auto", "sdpa", "flash_attention_2"), default="auto",
                    help="attention backend; auto = flash_attention_2 (flash-attn or a prebuilt HF Hub kernel) on "
                         "compute capability >= 8 when available, else sdpa")
    ap.add_argument("--fused-kernels", choices=("off", "norm", "all"), default="off",
                    help="Liger kernels (compute capability >= 8 + liger-kernel installed, else ignored): norm = fused "
                         "RMSNorm/RoPE/SwiGLU; all = norm + fused-linear-CE for the loss (-12%% peak memory, but ~20%% "
                         "slower on the RTX 2000 Ada, see docs/models/systems-roadmap.md B.1)")
    ap.add_argument("--optim", choices=("adamw", "paged_adamw8bit"), default="adamw",
                    help="paged_adamw8bit: bitsandbytes 8-bit paged AdamW (less GPU memory)")
    ap.add_argument("--final", choices=("last", "best-dev"), default="last",
                    help="best-dev: adapter/ = the checkpoint with the lowest dev loss (dev split only)")
    ap.add_argument("--resume", type=pathlib.Path, default=None,
                    help="checkpoint-N dir of a stopped run (same arguments) to continue from")
    ap.add_argument("--qlora", action="store_true", help="NF4 base (bitsandbytes, double quant, bf16 compute)")
    ap.add_argument("--stream-layers", action="store_true",
                    help="stream the frozen base decoder layers from pinned host RAM, one layer ahead "
                         "(stream_offload.py)")
    ap.add_argument("--stream-prefetch", type=int, default=1, help="--stream-layers: layers copied ahead of use")
    a = ap.parse_args(argv)
    set_py_include(a.py_include)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from fused_kernels import KernelReport, apply_fused_kernels, load_pretrained

    torch.set_num_threads(a.threads)    # the CPU is shared (a VM may be running); the GPU does the work
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    train_raw = read_jsonl(a.train_file or (a.data / "plans_train.jsonl"))
    rng.shuffle(train_raw)
    if a.max_train:
        train_raw = train_raw[: a.max_train]
    dev_raw = read_jsonl(a.data / "plans_dev.jsonl")
    rng.shuffle(dev_raw)
    dev_raw = dev_raw[: a.dev_rows]
    train = [e for e in (encode(tok, r["messages"], a.max_len) for r in train_raw) if e]
    dev = [e for e in (encode(tok, r["messages"], a.max_len) for r in dev_raw) if e]
    n_tok = sum(len(r["input_ids"]) for r in train)
    n_lab = sum(sum(1 for v in r["labels"] if v != -100) for r in train)
    print(json.dumps({"train_rows": len(train), "dev_rows": len(dev), "train_tokens": n_tok, "target_tokens": n_lab}), flush=True)

    attn = a.attn if device.type == "cuda" else "sdpa"
    streamer = None
    if a.stream_layers:
        if device.type != "cuda":
            raise SystemExit("--stream-layers needs the GPU")
        import stream_offload as SO
        # CPU load; with --qlora each decoder layer is quantised on the GPU, then parked in pinned RAM
        model, attn_impl = load_pretrained(AutoModelForCausalLM, a.base, attn, dtype=torch.bfloat16)
        streamer = SO.stream_layers(model, SO.find_decoder_layers(model), prefetch=a.stream_prefetch, device=device,
                                    prepare=(lambda layer: SO.quantize_nf4_(layer, device)) if a.qlora else None)
        print(json.dumps({"stream_layers": streamer.summary()}), flush=True)
    else:
        kw = {}
        if a.qlora:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        # load straight onto the GPU (no CPU copy of the weights first)
        model, attn_impl = load_pretrained(AutoModelForCausalLM, a.base, attn, dtype=torch.bfloat16,
                                           device_map={"": device.index or 0} if device.type == "cuda" else None, **kw)
    kreport = (apply_fused_kernels(model, fused_linear_cross_entropy=a.fused_kernels == "all")
               if a.fused_kernels != "off" and device.type == "cuda"
               else KernelReport(reason="--fused-kernels off" if a.fused_kernels == "off" else "cpu"))
    flce = kreport.flce
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules="all-linear")
    model = get_peft_model(model, lcfg)
    resume_step = 0
    if a.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        resume_step = int(a.resume.name.rsplit("-", 1)[1])
        res = set_peft_model_state_dict(model, load_file(str(a.resume / "adapter_model.safetensors"), device=str(device)))
        if getattr(res, "unexpected_keys", None):
            raise SystemExit(f"resume: unexpected adapter keys {res.unexpected_keys[:3]}")
    model.train()                      # checkpointing is only active in train mode
    causal = model.base_model.model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    if streamer is not None and any(p.device != device for p in params):
        raise SystemExit("--stream-layers: LoRA weights must be on the GPU")
    if a.optim == "paged_adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99),
                                **fused_adamw_kwargs(params))

    epochs_int = max(1, math.ceil(a.epochs))
    plan = []
    for ep in range(epochs_int):
        b = make_batches(train, a.max_tokens, a.max_bs, rng)
        if ep == epochs_int - 1 and a.epochs < epochs_int:
            b = b[: int(len(b) * (a.epochs - ep))]
        plan += b
    total_opt = max(1, len(plan) // a.accum)
    warm = max(1, int(0.05 * total_opt))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_opt)))))
    opt_restored = False
    if resume_step:
        if (a.resume / "optimizer.pt").exists():
            st = torch.load(a.resume / "optimizer.pt", map_location=device, weights_only=False)
            opt.load_state_dict(st["opt"])
            opt_restored = True
        for _ in range(resume_step):           # fast-forward the LR schedule without stepping the optimizer
            sched.last_epoch += 1
        for g, lr in zip(opt.param_groups, sched.get_lr()):
            g["lr"] = lr
        sched._last_lr = [g["lr"] for g in opt.param_groups]

    def dev_loss() -> float:
        model.eval()
        tot = cnt = 0.0
        with torch.no_grad():
            for ids in make_batches(dev, a.max_tokens, a.max_bs, None):
                x, y, att, sel, _ = collate(dev, ids, pad_id, device)
                loss, n = lm_loss(causal, x, y, att, a.loss_chunk, sel, flce=flce)
                tot += float(loss) * n
                cnt += n
        model.train()
        return tot / max(1.0, cnt)

    a.out.mkdir(parents=True, exist_ok=True)
    log_f = (a.out / "train_log.jsonl").open("a")
    t0 = time.time()
    if resume_step:
        prior = [r for r in read_jsonl(a.out / "train_log.jsonl") if "dev_loss" in r and r["step"] <= resume_step]
        d0 = next((r["dev_loss"] for r in prior if r["step"] == 0), float("nan"))
        best = min(((r["dev_loss"], r["step"]) for r in prior if r["step"] > 0), default=(float("inf"), 0))
        rec = {"resume_from": resume_step, "optimizer_restored": opt_restored, "best_so_far": best}
        print(json.dumps(rec), flush=True)
        log_f.write(json.dumps(rec) + "\n")
    else:
        d0 = dev_loss()
        print(json.dumps({"step": 0, "dev_loss": round(d0, 4)}), flush=True)
        log_f.write(json.dumps({"step": 0, "dev_loss": d0}) + "\n")
        best = (d0, 0)
    step = resume_step
    micro = resume_step * a.accum
    run_loss = RunningMean()       # token-weighted loss on the GPU; read back only every 10 steps
    run_tok, run_t = 0, time.time()
    stopped = "done"
    for ids in plan[resume_step * a.accum:]:
        x, y, att, sel, n_real = collate(train, ids, pad_id, device)
        loss, n = lm_loss(causal, x, y, att, a.loss_chunk, sel, flce=flce)
        run_tok += n_real
        (loss / a.accum).backward()
        run_loss.update(loss.detach(), n)
        micro += 1
        if micro % a.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            rec = {"step": step, "of": total_opt, "loss": round(run_loss.compute(), 4),
                   "lr": sched.get_last_lr()[0], "tok_s": int(run_tok / max(1e-6, time.time() - run_t)),
                   "gpu_util": gpu_util(), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                   if device.type == "cuda" else None, "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            run_loss.reset()
            run_tok, run_t = 0, time.time()
        over = (time.time() - t0) / 60 > a.budget_min
        if step % a.eval_every == 0 or over:
            d = dev_loss()
            rec = {"step": step, "dev_loss": round(d, 4), "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            model.save_pretrained(a.out / f"checkpoint-{step}")
            torch.save({"opt": opt.state_dict(), "step": step}, a.out / f"checkpoint-{step}" / "optimizer.pt")
            if d < best[0]:
                best = (d, step)
        if over:
            stopped = "time budget"
            break
    final_dev = dev_loss()
    if final_dev < best[0]:
        best = (final_dev, step)
    chosen = "last"
    if a.final == "best-dev" and best[1] != step and best[1] > 0:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(a.out / f"checkpoint-{best[1]}" / "adapter_model.safetensors")))
        chosen = f"checkpoint-{best[1]} (lowest dev loss)"
    model.save_pretrained(a.out / "adapter")
    tok.save_pretrained(a.out / "adapter")
    secs = time.time() - t0
    metrics = {"base": a.base, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "train_rows": len(train), "train_tokens": n_tok, "target_tokens": n_lab, "dev_rows": len(dev),
               "optimizer_steps": step, "planned_steps": total_opt, "stopped": stopped,
               "lora": {"r": a.rank, "alpha": 2 * a.rank, "dropout": 0.05, "target": "all-linear", "trainable": trainable},
               "lr": a.lr, "accum": a.accum, "max_tokens": a.max_tokens, "epochs": a.epochs,
               "dev_loss_start": round(d0, 4), "dev_loss_final": round(final_dev, 4), "best_ckpt": best,
               "adapter_from": chosen, "optim": a.optim, "max_len": a.max_len, "max_bs": a.max_bs,
               "loss_chunk": a.loss_chunk, "attn": attn_impl, "fused_kernels": kreport.as_dict(),
               "resumed_from": resume_step or None, "qlora": a.qlora,
               "stream_layers": streamer.summary() if streamer else None,
               "resume_optimizer_restored": opt_restored if resume_step else None,
               "train_seconds": round(secs, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
               if device.type == "cuda" else None}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
