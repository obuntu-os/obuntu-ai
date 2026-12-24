#!/usr/bin/env python3
"""LoRA fine-tune of GUI-Owl-1.5-2B into the Obuntu actor v0 (bf16, gradient checkpointing, 8 GB card).

    flock ~/obuntu-models/gpu.lock env CUDA_VISIBLE_DEVICES=0 \
      /root/obuntu-models/venv/bin/python tools/training/actor/train_actor.py \
      --data ~/obuntu-models/actor-v0/data/train.jsonl --out ~/obuntu-models/actor-v0/run1

Rows come from actor_data.py (mode elements / pixels / native). Loss only on the answer tokens. Saves the
adapter every --save-every optimizer steps and stops cleanly after --max-minutes.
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
from collections import deque

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from gpu_meter import RunningMean, fused_adamw_kwargs, prefetch  # noqa: E402

BASE = "/root/obuntu-models/base/GUI-Owl-1.5-2B"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))     # tools/training: fused_kernels


def compute_kd_loss(logits, tgt_ids, kd_topk, kd_alpha: float = 0.5, kd_temp: float = 2.0):
    """Mix hard next-token CE with offline top-k teacher KL divergence on answer positions.

    `logits`: (N, V) float32 student logits over the N answer tokens.
    `tgt_ids`: (N,) long target token IDs.
    `kd_topk`: list of length <= N where entry t is [[tok_id, teacher_logp], ...] (or empty).
    Because teacher_logp = log_softmax(z_T) = z_T - c, softmax(teacher_logp / T) equals the
    exact temperature-scaled teacher distribution restricted to the top-k support.
    """
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, tgt_ids)
    if kd_alpha <= 0.0 or not kd_topk:
        return ce
    n_pos, vocab_size = logits.shape
    t = max(1e-3, float(kd_temp))
    kl_terms = []
    for pos in range(min(n_pos, len(kd_topk))):
        entries = kd_topk[pos]
        if not entries:
            continue
        pairs = [(int(e[0]), float(e[1])) for e in entries if 0 <= int(e[0]) < vocab_size]
        if not pairs:
            continue
        t_ids = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=logits.device)
        t_lp = torch.tensor([p[1] for p in pairs], dtype=torch.float32, device=logits.device)
        log_p = F.log_softmax(t_lp / t, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(logits[pos] / t, dim=-1).index_select(0, t_ids)
        kl_terms.append((p * (log_p - log_q)).sum() * (t * t))
    if not kl_terms:
        return ce
    kl = torch.stack(kl_terms).mean()
    return (1.0 - kd_alpha) * ce + kd_alpha * kl


class LoRAEMA:
    """Exponential moving average over trainable (LoRA) parameters with early-step warmup."""

    def __init__(self, model, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def update(self, model, step: int) -> None:
        import torch
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def save_pretrained(self, model, path: pathlib.Path) -> None:
        import torch
        backup = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.data.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
        try:
            model.save_pretrained(path)
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backup:
                        p.data.copy_(backup[name])


def answer_loss(model, batch, n_prompt: int, flce: bool = False,
                kd_topk=None, kd_alpha: float = 0.0, kd_temp: float = 2.0):
    """Mean next-token CE (plus optional offline top-k KL) over answer tokens (n_prompt..L-1).

    Logits are only built where the answer is. flce=True runs the decoder body, then Liger's
    fused-linear-cross-entropy on those positions when KD is not active: no logits tensor at all
    and no lm_head recompute in backward. `model` is the PEFT-wrapped (or plain) HF model.
    """
    ids = batch["input_ids"]
    use_kd = bool(kd_topk) and kd_alpha > 0.0
    if flce and not use_kd:
        from fused_kernels import fused_linear_ce
        inner = model.get_base_model() if hasattr(model, "get_base_model") else model     # PeftModel -> HF model
        hs = inner.model(**batch).last_hidden_state[0, n_prompt - 1:-1]
        return fused_linear_ce(hs, inner.lm_head.weight, ids[0, n_prompt:], reduction="mean")
    k = ids.shape[1] - n_prompt + 1                 # logits only where the answer is: saves ~1 GB of vocab logits
    logits = model(**batch, logits_to_keep=k).logits[:, :-1].float()
    return compute_kd_loss(logits.reshape(-1, logits.shape[-1]), ids[:, n_prompt:].reshape(-1),
                           kd_topk if use_kd else None, kd_alpha=kd_alpha, kd_temp=kd_temp)


def load_row_image(image_path: str | pathlib.Path, view: list[int] | tuple[int, ...] | None = None,
                   max_pixels: int = 1_350_000):
    """Open an image, apply an optional pixel-space `view` crop [x0, y0, x1, y1], and cap area at `max_pixels`."""
    from PIL import Image
    im = Image.open(image_path).convert("RGB")
    if view and len(view) == 4:
        x0, y0, x1, y1 = (int(v) for v in view)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(im.width, x1), min(im.height, y1)
        if x1 > x0 and y1 > y0:
            im = im.crop((x0, y0, x1, y1))
    s = (max_pixels / max(1, im.width * im.height)) ** 0.5
    if s < 1.0:
        im = im.resize((max(28, int(im.width * s)), max(28, int(im.height * s))), Image.LANCZOS)
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--qlora", action="store_true", help="Load base model in 4-bit NF4 QLoRA (fits 4B/8B on 8-16 GB GPU)")
    ap.add_argument("--init-adapter", default="", help="optional LoRA adapter to resume/continue training from")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--min-pixels", type=int, default=0,
                    help="processor min_pixels (0 = processor default; 1048576 matches llama-server --image-min-tokens 1024)")
    ap.add_argument("--max-pixels", type=int, default=1_350_000)
    ap.add_argument("--kd-alpha", type=float, default=0.0,
                    help="weight on offline top-k teacher KL divergence when a row carries `kd_topk` (0 = pure SFT)")
    ap.add_argument("--kd-temp", type=float, default=2.0, help="distillation temperature T for top-k KL")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA decay for LoRA weights (e.g. 0.995; 0 = disabled). Saves lora-ema alongside lora.")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--attn", choices=("auto", "sdpa", "flash_attention_2"), default="auto",
                    help="attention backend (vision tower and decoder); auto = flash_attention_2 (flash-attn or a "
                         "prebuilt HF Hub kernel) on compute capability >= 8 when available, else sdpa")
    ap.add_argument("--fused-kernels", choices=("off", "norm", "all"), default="off",
                    help="Liger kernels (compute capability >= 8 + liger-kernel installed, else ignored): norm = fused "
                         "RMSNorm/RoPE; all = norm + fused-linear-CE for the loss (see docs/models/systems-roadmap.md B.1)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--save-every", type=int, default=50)
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or "NVIDIA" not in torch.cuda.get_device_name(0).upper():
        sys.exit("CUDA only on the NVIDIA card: set CUDA_VISIBLE_DEVICES=0")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "datasets"))
    from decontam import guard_paths
    from fused_kernels import KernelReport, apply_fused_kernels, load_pretrained

    guard_paths([a.data])
    with open(a.data, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    if any(r.get("EVAL_ONLY") for r in rows):
        sys.exit(f"Refusing to train on rows marked EVAL_ONLY in {a.data}")
    guard_paths([r["image"] for r in rows if r.get("image")])            # refuses EVAL_ONLY directories across ALL rows
    random.Random(a.seed).shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    n_total = int(len(rows) * a.epochs)
    plan = [rows[i % len(rows)] for i in range(n_total)]
    n_kd_rows = sum(1 for r in plan if r.get("kd_topk"))

    px_kw: dict[str, object] = {"max_pixels": a.max_pixels}
    if a.min_pixels > 0:
        px_kw["min_pixels"] = a.min_pixels
    proc = AutoProcessor.from_pretrained(a.base, **px_kw)
    load_kw: dict[str, object] = {"device_map": {"": 0}}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kw["dtype"] = torch.bfloat16
    model, attn_impl = load_pretrained(AutoModelForImageTextToText, a.base, a.attn, **load_kw)
    kreport = (apply_fused_kernels(model, fused_linear_cross_entropy=a.fused_kernels == "all")
               if a.fused_kernels != "off" else KernelReport(reason="--fused-kernels off"))
    flce = kreport.flce
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    ema = LoRAEMA(model, decay=a.ema_decay) if a.ema_decay > 0.0 else None
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, **fused_adamw_kwargs(params))
    steps_total = math.ceil(len(plan) / a.accum)
    warm = max(3, steps_total // 20)

    def lr_at(s: int) -> float:
        if s < warm:
            return a.lr * (s + 1) / warm
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps_total - warm))))

    def encode(r):
        msgs = []
        if r.get("system"):
            msgs.append({"role": "system", "content": [{"type": "text", "text": r["system"]}]})
        user = [{"type": "text", "text": r["user"]}]
        im = None
        if r.get("image"):
            im = load_row_image(r["image"], view=r.get("view"), max_pixels=a.max_pixels)
            user = [{"type": "image"}] + user
        msgs.append({"role": "user", "content": user})
        full = msgs + [{"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]}]
        kw = {"images": [im]} if im is not None else {}
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        n_prompt = len(proc(text=[prompt], return_tensors="pt", **kw)["input_ids"][0])
        text = proc.apply_chat_template(full, tokenize=False)
        batch = proc(text=[text], return_tensors="pt", **kw)
        # CPU tensors, pinned: the main thread does the non_blocking copy (this runs in a prefetch thread)
        return {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in batch.items()}, n_prompt

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({**{k: str(v) for k, v in vars(a).items()},
                                                 "plan_rows": len(plan), "kd_rows": n_kd_rows,
                                                 "attn_used": attn_impl, "fused_kernels_used": kreport.as_dict()}, indent=1))
    log = open(a.out / "train.log", "a")
    t0 = time.time()
    model.train()
    run_loss, step = RunningMean(), 0     # GPU-side accumulators; read back only at log steps
    by_mode: dict[str, deque] = {}        # last 40 detached loss tensors per mode
    # the next sample's image decode + processor calls run in a background thread while this step trains
    for i, (r, cpu_batch, n_prompt) in enumerate(prefetch(lambda r: (r, *encode(r)), plan)):
        batch = {k: v.to(0, non_blocking=True) if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = answer_loss(model, batch, n_prompt, flce,
                               kd_topk=r.get("kd_topk"), kd_alpha=a.kd_alpha, kd_temp=a.kd_temp)
        (loss / a.accum).backward()
        ld = loss.detach()
        run_loss.update(ld)
        by_mode.setdefault(r.get("mode", "native"), deque(maxlen=40)).append(ld)
        if (i + 1) % a.accum == 0 or i + 1 == len(plan):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if ema is not None:
                ema.update(model, step)
            if step % 5 == 0:
                vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                modes = list(by_mode)
                means = torch.stack([torch.stack(list(by_mode[m])).double().mean() for m in modes]).tolist()
                msg = {"step": step, "of": steps_total, "loss": round(run_loss.pop(), 4),
                       "min": round((time.time() - t0) / 60, 1), "gpu_gb": vram_gb,
                       "by_mode": {m: round(v, 3) for m, v in zip(modes, means)}}
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
            if step % a.save_every == 0:
                model.save_pretrained(a.out / "lora")
                if ema is not None:
                    ema.save_pretrained(model, a.out / "lora-ema")
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time budget reached; stopping", flush=True)
            break
    model.save_pretrained(a.out / "lora")
    if ema is not None:
        ema.save_pretrained(model, a.out / "lora-ema")
    (a.out / "done.json").write_text(json.dumps({"samples_seen": i + 1, "optimizer_steps": step,
                                                 "kd_rows": n_kd_rows, "ema_decay": a.ema_decay,
                                                 "minutes": round((time.time() - t0) / 60, 1)}))
    print("saved", a.out / "lora")
    return 0


if __name__ == "__main__":
    sys.exit(main())
