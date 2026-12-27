#!/usr/bin/env python3
"""Local Actor Lite LoRA train on the distillation mix. GPU only, train split only.

    flock ~/obuntu-models/gpu.lock /root/obuntu-models/venv/bin/python \
        tools/training/train_lite_local.py \
        --data ~/obuntu-models/distill-lite/train_text_actor.jsonl \
        --out ~/obuntu-models/actor-lite-distill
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

EVAL_MARKERS = ("EVAL_ONLY", ".EVAL_ONLY")


def is_eval_only(path: pathlib.Path) -> bool:
    path = path.resolve()
    return any((d / m).exists() for d in [path.parent, *path.parent.parents] for m in EVAL_MARKERS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--init-adapter", default="", help="Optional existing PEFT LoRA adapter to resume from")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()

    data = pathlib.Path(a.data)
    out = pathlib.Path(a.out)
    if is_eval_only(data) or is_eval_only(out):
        raise SystemExit("refusing EVAL_ONLY path")
    rows = [json.loads(ln) for ln in data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r.get("EVAL_ONLY") or r.get("split") == "heldout" for r in rows):
        raise SystemExit("refusing held-out rows")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("Lite train needs the local GPU")

    # Triton/Liger need Python.h. Use the local header copy already extracted for S2.
    hdr = pathlib.Path("/root/obuntu-models/pyhdr/root/usr/include")
    if (hdr / "python3.14" / "Python.h").is_file():
        old = os.environ.get("C_INCLUDE_PATH", "")
        os.environ["C_INCLUDE_PATH"] = f"{hdr}:{old}" if old else str(hdr)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa", use_kernels=False,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        ))

    samples: list[tuple[list[int], int]] = []
    for r in rows:
        prompt = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["user"]},
        ]
        ans = r.get("answer") or r.get("assistant")
        if not ans:
            continue
        full = prompt + [{"role": "assistant", "content": ans}]
        prompt_ids = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(full, tokenize=True, add_generation_prompt=False)
        if not isinstance(prompt_ids, list):
            prompt_ids = prompt_ids["input_ids"]
        if not isinstance(full_ids, list):
            full_ids = full_ids["input_ids"]
        if len(full_ids) > 2048 or len(prompt_ids) >= len(full_ids):
            continue
        samples.append((full_ids, len(prompt_ids)))
    if not samples:
        raise SystemExit("no trainable rows")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    device = next(model.parameters()).device
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"
    rng = random.Random(7)
    step = 0
    n_micro = 0
    t0 = time.time()
    model.train()
    print(json.dumps({"rows": len(rows), "samples": len(samples), "base": a.base}), flush=True)

    for ep in range(a.epochs):
        rng.shuffle(samples)
        for ids, n_prompt in samples:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            k = len(ids) - n_prompt + 1
            logits = model(input_ids=x, logits_to_keep=k).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, n_prompt:].reshape(-1))
            (loss / a.accum).backward()
            n_micro += 1
            if n_micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0 or step >= a.max_steps:
                    rec = {"step": step, "epoch": ep + 1, "loss": round(float(loss.detach()), 4),
                           "min": round((time.time() - t0) / 60, 2)}
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                if step >= a.max_steps:
                    break
        if step >= a.max_steps:
            break

    model.save_pretrained(out / "lora")
    tok.save_pretrained(out / "lora")
    (out / "train.json").write_text(json.dumps({
        "steps": step, "samples": len(samples), "minutes": round((time.time() - t0) / 60, 2),
        "base": a.base, "data": str(data),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(out / "lora"), "steps": step}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
