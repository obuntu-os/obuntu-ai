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


def iter_step_groups(
    examples: list[dict[str, list[int]]],
    grad_accum: int,
    seed: int,
) -> list[list[dict[str, list[int]]]]:
    """Length-bucket examples into step groups of size `grad_accum` (preserving any trailing partial group)."""
    if not examples:
        return []
    grad_accum = max(1, int(grad_accum))
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    groups = [[examples[i] for i in order[j : j + grad_accum]] for j in range(0, len(order), grad_accum)]
    random.Random(seed).shuffle(groups)
    return groups


def pad_micro_batch(
    batch: list[dict[str, list[int]]],
    pad_id: int,
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Pad a micro-batch to its local max sequence length and return (input_ids, attention_mask, labels)."""
    max_t = max(len(ex["input_ids"]) for ex in batch)
    ids_out: list[list[int]] = []
    mask_out: list[list[int]] = []
    lbl_out: list[list[int]] = []
    for ex in batch:
        n = len(ex["input_ids"])
        pad_n = max_t - n
        ids_out.append(ex["input_ids"] + [pad_id] * pad_n)
        mask_out.append([1] * n + [0] * pad_n)
        lbl_out.append(ex["labels"] + [-100] * pad_n)
    return ids_out, mask_out, lbl_out


def step_lr(step: int, total_steps: int, warmup: int, peak_lr: float) -> float:
    if step <= warmup:
        return peak_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return peak_lr * 0.1 + 0.9 * peak_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def assistant_only_ce_loss(model, ids, mask, lbl):
    """Exact causal LM cross-entropy running `lm_head` only on non-masked label tokens.

    Mathematically identical to full-sequence `cross_entropy(ignore_index=-100)` while
    cutting peak logits VRAM ~10-20x on assistant-masked datasets where ~90% of tokens are prompt.
    Falls back to `model(..., labels=lbl).loss` for models without `(model, lm_head)` attributes.
    """
    import torch.nn.functional as F

    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base_causal, "model", None)
    lm_head = getattr(base_causal, "lm_head", None)
    if backbone is None or lm_head is None:
        return model(input_ids=ids, attention_mask=mask, labels=lbl).loss

    out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    shift_h = hidden[:, :-1, :]
    shift_y = lbl[:, 1:]
    keep = shift_y != -100
    if not bool(keep.any()):
        return shift_h.sum() * 0.0
    logits = lm_head(shift_h[keep]).float()
    return F.cross_entropy(logits, shift_y[keep])


def train_epochs(
    model,
    opt,
    encoded: list[dict[str, list[int]]],
    *,
    epochs: int,
    grad_accum: int,
    micro_bs: int,
    pad_id: int,
    lr: float,
    seed: int,
    device,
    dtype,
    scaler=None,
    budget_min: float = 0.0,
    save_fn=None,
    save_every_steps: int = 50,
) -> tuple[int, float, bool]:
    """Run LoRA training over `epochs`, applying every optimizer step including the final partial group."""
    import torch

    if not encoded:
        return 0, 0.0, False
    steps_per_ep = math.ceil(len(encoded) / max(1, grad_accum))
    total_steps = max(1, steps_per_ep * epochs)
    warmup = max(1, min(total_steps, max(10, int(0.06 * total_steps))))
    micro_bs = max(1, int(micro_bs))
    t0 = time.time()
    step = 0
    paused = False
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)

    model.train()
    for ep in range(epochs):
        groups = iter_step_groups(encoded, grad_accum, seed + ep)
        for group in groups:
            if budget_min > 0 and (time.time() - t0) >= budget_min * 60.0:
                paused = True
                break
            opt.zero_grad(set_to_none=True)
            group_n = len(group)
            group_loss = 0.0
            for i in range(0, group_n, micro_bs):
                mb = group[i : i + micro_bs]
                ids_l, mask_l, lbl_l = pad_micro_batch(mb, pad_id)
                ids = torch.tensor(ids_l, dtype=torch.long, device=device)
                mask = torch.tensor(mask_l, dtype=torch.long, device=device)
                lbl = torch.tensor(lbl_l, dtype=torch.long, device=device)
                scale_w = len(mb) / float(group_n)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                    raw_loss = assistant_only_ce_loss(model, ids, mask, lbl)
                    loss = raw_loss * scale_w
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                group_loss += float(raw_loss.detach().item()) * scale_w
            step += 1
            lr_now = step_lr(step, total_steps, warmup, lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            if scaler is not None and scaler.is_enabled():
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
                    f"[ep {ep+1}/{epochs} step {step}/{total_steps}] "
                    f"train_loss={group_loss:.4f} lr={lr_now:.2e} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            if save_fn is not None and save_every_steps > 0 and step % save_every_steps == 0:
                save_fn(step)
        if paused:
            break
    return step, time.time() - t0, paused


def eval_loss(model, tok, dev_rows: list[dict[str, Any]], max_len: int, device, dtype) -> float:
    import torch

    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    with torch.no_grad():
        for row in dev_rows[:200]:
            enc = encode_chat(tok, row["messages"], max_len)
            if enc is None:
                continue
            ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            lbl = torch.tensor([enc["labels"]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                loss = assistant_only_ce_loss(model, ids, mask, lbl)
            n_t = int((lbl[:, 1:] != -100).sum().item())
            tot_loss += float(loss.item()) * n_t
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
    ap.add_argument("--micro-bs", type=int, default=4, help="Examples per forward micro-batch")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--qlora", action="store_true", help="Load 4-bit NF4 base (needed on 8 GB GPUs)")
    ap.add_argument("--save-every-steps", type=int, default=50, help="Periodic adapter checkpoint interval (0=off)")
    ap.add_argument("--budget-min", type=float, default=0.0, help="Stop cleanly and save after N minutes (0=unlimited)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Real hardware bf16 only (Ampere+ / sm_80+); T4 (sm_75) emulates bf16 very slowly.
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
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

    load_kw: dict[str, Any] = {"dtype": dtype}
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

    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.qlora:
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
            print("Using bitsandbytes PagedAdamW8bit optimizer", flush=True)
        except Exception:
            opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    base_val = eval_loss(model, tok, dev_rows, args.max_len, device, dtype)
    print(f"[step 0] base dev_loss={base_val:.4f}", flush=True)

    adapter_dir = out_dir / "adapter"

    def save_periodic(step_i: int) -> None:
        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
        print(f"[ckpt] saved adapter at step {step_i}", flush=True)

    step, elapsed, paused = train_epochs(
        model,
        opt,
        encoded,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        micro_bs=args.micro_bs,
        pad_id=int(tok.pad_token_id),
        lr=args.lr,
        seed=args.seed,
        device=device,
        dtype=dtype,
        scaler=scaler,
        budget_min=args.budget_min,
        save_fn=save_periodic if args.save_every_steps > 0 else None,
        save_every_steps=args.save_every_steps,
    )

    final_val = eval_loss(model, tok, dev_rows, args.max_len, device, dtype)
    gen_eval = eval_json_validity(model, tok, dev_rows, device, n_check=32)
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    metrics = {
        "base": args.base,
        "train_examples": len(encoded),
        "epochs": args.epochs,
        "steps": step,
        "paused_by_budget": paused,
        "base_dev_loss": round(base_val, 4),
        "final_dev_loss": round(final_val, 4),
        "gen_eval": gen_eval,
        "elapsed_sec": round(elapsed, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
