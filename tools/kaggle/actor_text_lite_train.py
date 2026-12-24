#!/usr/bin/env python3
"""Kaggle GPU runner for Obuntu's lightweight English-only Text-Element Actor (`obuntu-actor-lite`).

Fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, ~494M params -> ~350 MB Q4_K_M GGUF,
~50-100 ms/step on CPU) specifically for Obuntu Pilot's text-only accessibility/OCR element-selection
mode (`TextOnlyPlanner`) and native desktop actions.

Trains strictly on decontaminated public + synthetic + throwaway-Gym-VM text rows mounted under
`/kaggle/input/` (`train_text_actor.jsonl`). Never uses personal data or held-out eval sets.

Opt-in: `OBUNTU_INTENT_KINDS_WEIGHT` (default 0 = off) mixes in `intent_kinds_actor.jsonl`, the TRAIN split of
`tools/datasets/gen_intent_kinds.py` (setting vs app vs website vs action inside an app). 1.0 = every row once,
0.5 = half of them, 2.0 = twice. The file is refused when it sits under an EVAL_ONLY marker.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT_DIR = WORK / "actor-text-lite"
BASE_MODEL = os.environ.get("OBUNTU_LITE_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
INTENT_KINDS_WEIGHT = float(os.environ.get("OBUNTU_INTENT_KINDS_WEIGHT", "0") or 0)
KL_ANCHOR_BETA = float(os.environ.get("OBUNTU_KL_ANCHOR_BETA", "0") or 0)
KL_ANCHOR_TEMP = float(os.environ.get("OBUNTU_KL_ANCHOR_TEMP", "1.0") or 1.0)
ANCHOR_ADAPTER = os.environ.get("OBUNTU_ANCHOR_ADAPTER", "").strip()
KL_ANCHOR_ALL = os.environ.get("OBUNTU_KL_ANCHOR_ALL", "0").strip() in ("1", "true", "yes")
EVAL_MARKERS = ("EVAL_ONLY", ".EVAL_ONLY")


def find_dataset() -> pathlib.Path:
    for p in sorted(INPUT.rglob("train_text_actor.jsonl")):
        return p
    raise SystemExit("train_text_actor.jsonl not found under /kaggle/input/")


def find_intent_kinds() -> pathlib.Path | None:
    for p in sorted(INPUT.rglob("intent_kinds_actor.jsonl")):
        return p
    return None


def is_eval_only(path: pathlib.Path) -> bool:
    path = pathlib.Path(path).resolve()
    return any((d / m).exists() for d in [path.parent, *path.parent.parents] for m in EVAL_MARKERS)


def add_intent_kinds(rows: list[dict], path: pathlib.Path | None, weight: float, seed: int = 42) -> list[dict]:
    """rows plus round(weight * n) rows of the intent-kinds train file (whole copies first, then a seeded
    sample of the remainder). weight <= 0 or no file: rows unchanged. Evaluation data is refused."""
    if weight <= 0 or path is None:
        return rows
    if is_eval_only(path):
        raise SystemExit(f"refusing to train on evaluation data (EVAL_ONLY): {path}")
    extra = [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r.get("EVAL_ONLY") or r.get("split") == "heldout" for r in extra):
        raise SystemExit(f"refusing to train on evaluation data (rows marked EVAL_ONLY): {path}")
    whole, part = int(weight), weight - int(weight)
    picked = extra * whole
    if part > 0:
        rest = list(extra)
        random.Random(seed).shuffle(rest)
        picked += rest[: round(part * len(extra))]
    return rows + picked


def is_new_skill_row(row: dict) -> bool:
    """True for newly added skill rows (intent-kinds or explicit `_anchor_skip`) that should not be
    pulled back toward the old model's answers."""
    if row.get("_anchor_skip"):
        return True
    src = str(row.get("src") or row.get("source") or "")
    return src.startswith("intent_kinds")


def replace_with_teacher_answers(rows: list[dict], teacher_answers: dict[str, str]) -> list[dict]:
    """Pseudo-rehearsal (Experiment 2 Variant 0): replace old-mix targets with the shipped model's
    own greedy outputs keyed by row id, leaving newly added rows untouched."""
    out: list[dict] = []
    for r in rows:
        rid = r.get("id")
        if not is_new_skill_row(r) and rid is not None and str(rid) in teacher_answers:
            r2 = dict(r)
            if "answer" in r2 and r2["answer"] is not None:
                r2["answer"] = teacher_answers[str(rid)]
            else:
                r2["assistant"] = teacher_answers[str(rid)]
            out.append(r2)
        else:
            out.append(r)
    return out


def compute_anchored_loss(
    student_logits,
    targets,
    *,
    teacher_logits=None,
    kl_beta: float = 0.0,
    temp: float = 1.0,
):
    """Cross-entropy plus optional forward KL to a frozen shipped-model anchor on answer tokens.

    Implements cross-stage distillation / pseudo-rehearsal (GLM-5 §4, McClelland et al. 1995):
    holds the shipped model's answer distribution in place on old-mix prompts while learning new rows.
    """
    import torch.nn.functional as F

    ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), targets.reshape(-1))
    if kl_beta <= 0.0 or teacher_logits is None:
        return ce, ce.detach(), None
    t = max(1e-4, float(temp))
    log_p = F.log_softmax(student_logits.float() / t, dim=-1)
    q = F.softmax(teacher_logits.detach().float() / t, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean") * (t * t)
    # batchmean divides by batch size; normalise per answer token to match mean cross-entropy scale.
    n_tok = max(1, int(targets.numel()))
    kl = kl * (targets.shape[0] / n_tok)
    return ce + float(kl_beta) * kl, ce.detach(), kl.detach()


def main() -> int:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46", "peft>=0.13", "accelerate"],
        check=True,
    )
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_path = find_dataset()
    rows = [json.loads(ln) for ln in data_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_base = len(rows)
    rows = add_intent_kinds(rows, find_intent_kinds(), INTENT_KINDS_WEIGHT)
    random.Random(42).shuffle(rows)
    print(f"Loaded {n_base} decontaminated text-actor rows from {data_path}"
          f" + {len(rows) - n_base} intent-kinds rows (weight {INTENT_KINDS_WEIGHT})", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if not use_bf16:
        # GradScaler cannot unscale fp16 grads: keep the trainable LoRA weights in fp32.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.print_trainable_parameters()

    anchor_model = None
    if KL_ANCHOR_BETA > 0:
        from peft import PeftModel
        if ANCHOR_ADAPTER:
            anchor_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map="auto")
            anchor_model = PeftModel.from_pretrained(anchor_base, ANCHOR_ADAPTER, is_trainable=False)
        else:
            anchor_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map="auto")
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        print(f"KL anchor active: beta={KL_ANCHOR_BETA}, temp={KL_ANCHOR_TEMP}, "
              f"adapter={ANCHOR_ADAPTER or 'base'}, all_rows={KL_ANCHOR_ALL}", flush=True)

    # Tokenize once: assistant-only supervised loss
    samples: list[tuple[list[int], int, bool]] = []  # (full ids, prompt length, use_anchor)
    max_len = 2048
    skipped = 0
    for r in rows:
        msgs_prompt = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["user"]},
        ]
        ans = r.get("answer") if r.get("answer") is not None else r["assistant"]
        msgs_full = msgs_prompt + [{"role": "assistant", "content": ans}]
        prompt_ids = tok.apply_chat_template(msgs_prompt, tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(msgs_full, tokenize=True, add_generation_prompt=False)
        if not isinstance(prompt_ids, list):
            prompt_ids = prompt_ids["input_ids"]
        if not isinstance(full_ids, list):
            full_ids = full_ids["input_ids"]
        if len(full_ids) > max_len or len(prompt_ids) >= len(full_ids):
            skipped += 1
            continue
        use_anchor = KL_ANCHOR_ALL or not is_new_skill_row(r)
        samples.append((full_ids, len(prompt_ids), use_anchor))
    print(f"Prepared {len(samples)} training sequences (skipped {skipped} > {max_len} tok)", flush=True)

    epochs = 3
    accum = 8
    lr = 2e-4
    total_steps = max(1, (len(samples) * epochs) // accum)
    warmup = max(20, int(total_steps * 0.06))

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "log.jsonl"
    model.train()
    device = next(model.parameters()).device
    step = 0
    t0 = time.time()
    loss_acc = 0.0
    n_micro = 0
    rng = random.Random(7)

    for ep in range(epochs):
        rng.shuffle(samples)
        for ids, n_prompt, use_anchor in samples:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            # Vocab logits only where the answer is: the full (seq x 151k) fp32 logits for a
            # 2k-token prompt are ~1.2 GB of activations that were never trained on.
            k = len(ids) - n_prompt + 1
            with torch.autocast("cuda", dtype=dtype):
                logits = model(input_ids=x, logits_to_keep=k).logits[:, :-1].float()
            t_logits = None
            if anchor_model is not None and use_anchor:
                with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                    t_logits = anchor_model(input_ids=x, logits_to_keep=k).logits[:, :-1].float()
            tot_loss, ce_det, _ = compute_anchored_loss(
                logits, x[:, n_prompt:], teacher_logits=t_logits,
                kl_beta=KL_ANCHOR_BETA if use_anchor else 0.0, temp=KL_ANCHOR_TEMP,
            )
            loss = tot_loss / accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc += float(ce_det)
            n_micro += 1

            if n_micro % accum == 0:
                cur_lr = lr_at(step)
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0 or step == total_steps:
                    rec = {
                        "step": step,
                        "of": total_steps,
                        "epoch": ep + 1,
                        "loss": round(loss_acc / max(1, accum * 25 if step % 25 == 0 else n_micro), 4),
                        "lr": round(cur_lr, 6),
                        "min": round((time.time() - t0) / 60, 1),
                    }
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a") as lf:
                        lf.write(json.dumps(rec) + "\n")
                    loss_acc = 0.0

    lora_dir = OUT_DIR / "lora"
    model.save_pretrained(lora_dir)
    tok.save_pretrained(lora_dir)
    print(f"Saved lightweight English text-actor LoRA to {lora_dir} in {(time.time() - t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
