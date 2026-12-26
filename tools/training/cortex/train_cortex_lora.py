#!/usr/bin/env python3
"""Train Obuntu-Cortex-4B (LoRA on Apache-2.0 Qwen/Qwen3-4B) for Obuntu Pilot v2.

Works cleanly on BOTH Kaggle GPU (T4/P100 16 GB, fp16/bf16 + gradient checkpointing)
and local RTX 2000 Ada (8 GB, 4-bit QLoRA or bf16 LoRA).

Trains strictly with assistant-only loss masking so the model learns concise `<think>`
planning + 100% valid Obuntu Pilot v2 JSON actions (`TaskMemory`, `run_in_terminal`,
`sequence`, `double_click`, failure recovery, critic rejection handling, honest `fail`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import time
from typing import Any


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def encode_chat(tok, messages: list[dict[str, str]], max_len: int) -> dict[str, list[int]] | None:
    prompt = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    # Qwen3 chat template with enable_thinking=False emits empty <think>\n\n</think>\n; strip it
    # when our assistant target provides its own concise <think>...</think>\n{...}.
    if prompt.endswith("<think>\n\n</think>\n"):
        prompt = prompt[: -len("<think>\n\n</think>\n")]
    target = messages[-1]["content"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    input_ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return {"input_ids": input_ids, "labels": labels}


def eval_loss(model, tok, dev_rows: list[dict[str, Any]], max_len: int, device, dtype) -> float:
    import torch

    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    with torch.no_grad():
        for row in dev_rows[:200]:
            enc = encode_chat(tok, row["messages"], max_len)
            if enc is None:
                continue
            ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([enc["labels"]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                out = model(input_ids=ids, labels=lbl)
            n_t = int((lbl != -100).sum().item())
            tot_loss += float(out.loss.item()) * n_t
            tot_tok += n_t
    model.train()
    return tot_loss / max(1, tot_tok)


def eval_json_validity(model, tok, dev_rows: list[dict[str, Any]], device, n_check: int = 32) -> dict[str, Any]:
    import torch

    model.eval()
    valid = 0
    action_match = 0
    checked = 0
    for row in dev_rows[:n_check]:
        prompt = tok.apply_chat_template(
            row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if prompt.endswith("<think>\n\n</think>\n"):
            prompt = prompt[: -len("<think>\n\n</think>\n")]
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(
                **ids,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        text = tok.decode(gen[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        body = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        checked += 1
        try:
            pred = json.loads(body)
            if isinstance(pred, dict) and "action" in pred:
                valid += 1
                gold_body = re.sub(r"<think>.*?</think>", "", row["messages"][-1]["content"], flags=re.S).strip()
                gold = json.loads(gold_body)
                if pred.get("action") == gold.get("action"):
                    action_match += 1
        except Exception:
            pass
    model.train()
    return {
        "checked": checked,
        "json_valid_pct": round(100.0 * valid / max(1, checked), 2),
        "action_match_pct": round(100.0 * action_match / max(1, checked), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Obuntu-Cortex-4B LoRA")
    ap.add_argument("--data", required=True, help="Directory with train.jsonl and dev.jsonl")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--qlora", action="store_true", help="Load 4-bit NF4 base (needed on 8 GB GPUs)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    data_dir = pathlib.Path(args.data)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(data_dir / "train.jsonl")
    dev_rows = read_jsonl(data_dir / "dev.jsonl")
    random.shuffle(train_rows)
    if args.max_train > 0:
        train_rows = train_rows[: args.max_train]

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kw: dict[str, Any] = {"torch_dtype": dtype}
    if args.qlora:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kw)
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.to(device)
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    encoded = [e for r in train_rows if (e := encode_chat(tok, r["messages"], args.max_len)) is not None]
    print(f"Encoded {len(encoded)}/{len(train_rows)} train examples (max_len={args.max_len})", flush=True)

    total_steps = max(1, (len(encoded) * args.epochs) // args.grad_accum)
    warmup = max(10, int(0.06 * total_steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    base_val = eval_loss(model, tok, dev_rows, args.max_len, device, dtype)
    print(f"[step 0] base dev_loss={base_val:.4f}", flush=True)

    t0 = time.time()
    step = 0
    accum = 0
    running = 0.0
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        random.shuffle(encoded)
        for ex in encoded:
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                loss = model(input_ids=ids, labels=lbl).loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.item()) * args.grad_accum
            accum += 1
            if accum >= args.grad_accum:
                step += 1
                if step <= warmup:
                    lr_now = args.lr * step / warmup
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr_now = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                if step % 25 == 0 or step == total_steps:
                    print(
                        f"[ep {ep+1}/{args.epochs} step {step}/{total_steps}] "
                        f"train_loss={running/accum:.4f} lr={lr_now:.2e} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
                running = 0.0
                accum = 0

    final_val = eval_loss(model, tok, dev_rows, args.max_len, device, dtype)
    gen_eval = eval_json_validity(model, tok, dev_rows, device, n_check=32)
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    metrics = {
        "base": args.base,
        "train_examples": len(encoded),
        "epochs": args.epochs,
        "steps": step,
        "base_dev_loss": round(base_val, 4),
        "final_dev_loss": round(final_val, 4),
        "gen_eval": gen_eval,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
