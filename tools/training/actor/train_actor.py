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

BASE = "/root/obuntu-models/base/GUI-Owl-1.5-2B"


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
    ap.add_argument("--max-pixels", type=int, default=1_350_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--save-every", type=int, default=50)
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or "NVIDIA" not in torch.cuda.get_device_name(0).upper():
        sys.exit("CUDA only on the NVIDIA card: set CUDA_VISIBLE_DEVICES=0")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "datasets"))
    from decontam import guard_paths

    with open(a.data, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    guard_paths([r["image"] for r in rows if r.get("image")][:5000])      # refuses EVAL_ONLY directories
    random.Random(3).shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    n_total = int(len(rows) * a.epochs)
    plan = [rows[i % len(rows)] for i in range(n_total)]

    proc = AutoProcessor.from_pretrained(a.base)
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
    model = AutoModelForImageTextToText.from_pretrained(a.base, **load_kw)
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
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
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
            im = Image.open(r["image"]).convert("RGB")
            s = (a.max_pixels / (im.width * im.height)) ** 0.5
            if s < 1:
                im = im.resize((max(28, int(im.width * s)), max(28, int(im.height * s))), Image.LANCZOS)
            user = [{"type": "image"}] + user
        msgs.append({"role": "user", "content": user})
        full = msgs + [{"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]}]
        kw = {"images": [im]} if im is not None else {}
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        n_prompt = len(proc(text=[prompt], return_tensors="pt", **kw)["input_ids"][0])
        text = proc.apply_chat_template(full, tokenize=False)
        batch = proc(text=[text], return_tensors="pt", **kw).to(0)
        return batch, n_prompt

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    log = open(a.out / "train.log", "a")
    t0 = time.time()
    model.train()
    run_loss, n_loss, step = 0.0, 0, 0
    by_mode: dict[str, list[float]] = {}
    for i, r in enumerate(plan):
        batch, n_prompt = encode(r)
        ids = batch["input_ids"]
        k = ids.shape[1] - n_prompt + 1                 # logits only where the answer is: saves ~1 GB of vocab logits
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch, logits_to_keep=k).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, n_prompt:].reshape(-1))
        (loss / a.accum).backward()
        run_loss += loss.item()
        n_loss += 1
        by_mode.setdefault(r["mode"], []).append(loss.item())
        if (i + 1) % a.accum == 0 or i + 1 == len(plan):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0:
                vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                msg = {"step": step, "of": steps_total, "loss": round(run_loss / n_loss, 4),
                       "min": round((time.time() - t0) / 60, 1), "gpu_gb": vram_gb,
                       "by_mode": {k: round(sum(v[-40:]) / len(v[-40:]), 3) for k, v in by_mode.items()}}
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
                run_loss, n_loss = 0.0, 0
            if step % a.save_every == 0:
                model.save_pretrained(a.out / "lora")
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time budget reached; stopping", flush=True)
            break
    model.save_pretrained(a.out / "lora")
    (a.out / "done.json").write_text(json.dumps({"samples_seen": i + 1, "optimizer_steps": step,
                                                 "minutes": round((time.time() - t0) / 60, 1)}))
    print("saved", a.out / "lora")
    return 0


if __name__ == "__main__":
    sys.exit(main())
