#!/usr/bin/env python3
"""Experiment 3: Engram hashed tables as the fast learner (Complementary Learning Systems).

Tests whether adapting ONLY the sparse, pattern-separated Engram n-gram tables to a new domain
achieves most of the new-domain loss reduction while forgetting less of the pretrained domain
(FineWeb-Edu held-out shard) compared to full fine-tuning or LoRA.

Arms compared at equal adaptation steps on the same new-domain batches and old/new held-out windows:
  - dense-full          full fine-tune of the pretrained equal-FLOPs dense model
  - dense-lora          LoRA (rank r) on dense model projections
  - engram-full         full fine-tune of the pretrained Engram model (backbone + projections + tables)
  - engram-tables-only  freeze backbone + projections; update ONLY the hashed Engram table via TableAdam
  - engram-tables+lora  update hashed Engram table via TableAdam + LoRA (rank r) on backbone projections

Usage:
    python3 tools/training/scratch/engram_cls_experiment.py \
        --manifest ~/obuntu-models/engram-proxy/shards16k/manifest.json \
        --dense-dir ~/obuntu-models/engram-proxy/ondevice/dense/seed0/dense \
        --engram-dir ~/obuntu-models/engram-proxy/ondevice/engram/seed0/engram-x2-h8x32n3 \
        --domain-jsonl ~/obuntu-models/distill-lite/train_text_actor.jsonl \
        --out ~/obuntu-models/cls-engram \
        --seeds 0,1
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import engram as E  # noqa: E402
import token_loader as TL  # noqa: E402

ALL_ARMS = ("dense-full", "dense-lora", "engram-full", "engram-tables-only", "engram-tables+lora")


def row_to_domain_text(row: dict[str, Any]) -> str:
    """Extract plain training text from either a `{text}` corpus row or an actor `{system,user,answer}` row."""
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"].strip()
    parts = []
    if row.get("user"):
        parts.append(str(row["user"]).strip())
    ans = row.get("answer") if row.get("answer") is not None else row.get("assistant")
    if ans:
        parts.append(str(ans).strip())
    return "\n".join(parts).strip()


def prepare_domain_tokens(
    domain_jsonl: pathlib.Path,
    tokenizer_json: pathlib.Path,
    *,
    eos_id: int,
    val_frac: float = 0.1,
    max_rows: int = 8000,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize a non-eval domain JSONL into disjoint train and val uint16 token arrays."""
    if any((d / m).exists() for d in domain_jsonl.resolve().parents for m in (".EVAL_ONLY", "EVAL_ONLY")):
        raise SystemExit(f"Refusing to adapt on an EVAL_ONLY file: {domain_jsonl}")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    docs: list[str] = []
    with domain_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("EVAL_ONLY") or r.get("split") == "heldout":
                raise SystemExit(f"Refusing EVAL_ONLY row in {domain_jsonl}")
            t = row_to_domain_text(r)
            if t:
                docs.append(t)
    rng = random.Random(seed)
    rng.shuffle(docs)
    if max_rows > 0:
        docs = docs[:max_rows]
    n_val = max(1, int(round(len(docs) * val_frac)))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]

    def encode_all(items: list[str]) -> np.ndarray:
        buf: list[int] = []
        for enc in tok.encode_batch(items):
            buf.extend(enc.ids)
            buf.append(eos_id)
        return np.asarray(buf, dtype=np.uint16)

    return encode_all(train_docs), encode_all(val_docs)


def sample_windows(arr: np.ndarray, seq_len: int, batch_size: int, n_batches: int, seed: int) -> list[np.ndarray]:
    """Deterministic non-overlapping or seeded random windows of shape `[batch_size, seq_len]`."""
    max_start = len(arr) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token array too short ({len(arr)}) for seq_len={seq_len}")
    rng = np.random.default_rng(seed)
    batches: list[np.ndarray] = []
    for _ in range(n_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        batch = np.stack([arr[s : s + seq_len].astype(np.int64) for s in starts], axis=0)
        batches.append(batch)
    return batches


def apply_lora_to_llama(lm, *, rank: int = 8, alpha: float = 16.0):
    """Attach lightweight LoRA adapters to attention + MLP linear projections and freeze base weights."""
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, a: float):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.scale = float(a) / max(1, int(r))
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    for p in lm.parameters():
        p.requires_grad_(False)
    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    replaced = 0
    for layer in lm.model.layers:
        for container in (layer.self_attn, layer.mlp):
            for name in target_names:
                mod = getattr(container, name, None)
                if isinstance(mod, nn.Linear):
                    setattr(container, name, LoRALinear(mod, rank, alpha))
                    replaced += 1
    return replaced


def load_pretrained_dense(dense_dir: pathlib.Path):
    from transformers import LlamaForCausalLM

    hf_dir = dense_dir / "hf-pretrained" if (dense_dir / "hf-pretrained").is_dir() else dense_dir
    return LlamaForCausalLM.from_pretrained(hf_dir)


def load_pretrained_engram(engram_dir: pathlib.Path):
    import torch
    from transformers import LlamaForCausalLM

    hf_dir = engram_dir / "hf-backbone"
    lm = LlamaForCausalLM.from_pretrained(hf_dir)
    ck = torch.load(engram_dir / "engram.pt", map_location="cpu", weights_only=False)
    cfg_d = dict(ck["config"])
    cfg_d["token_map"] = tuple(cfg_d["token_map"])
    cfg_d["layers"] = tuple(cfg_d["layers"])
    cfg = E.EngramConfig(**cfg_d)
    model = E.EngramLlama(lm, cfg)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("lm.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"Engram checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
    return model


def configure_arm(arm: str, dense_dir: pathlib.Path, engram_dir: pathlib.Path, *, lora_rank: int = 8):
    """Return `(model, dense_trainable_params, use_table_opt)` for one CLS arm."""
    if arm == "dense-full":
        model = load_pretrained_dense(dense_dir)
        return model, list(model.parameters()), False
    if arm == "dense-lora":
        model = load_pretrained_dense(dense_dir)
        apply_lora_to_llama(model, rank=lora_rank, alpha=2.0 * lora_rank)
        return model, [p for p in model.parameters() if p.requires_grad], False
    if arm == "engram-full":
        model = load_pretrained_engram(engram_dir)
        return model, model.dense_parameters(), True
    if arm == "engram-tables-only":
        model = load_pretrained_engram(engram_dir)
        for p in model.dense_parameters():
            p.requires_grad_(False)
        model.table.weight.requires_grad_(True)
        return model, [], True
    if arm == "engram-tables+lora":
        model = load_pretrained_engram(engram_dir)
        apply_lora_to_llama(model.lm, rank=lora_rank, alpha=2.0 * lora_rank)
        for p in model.engram.parameters():
            p.requires_grad_(False)
        model.table.weight.requires_grad_(True)
        return model, [p for p in model.lm.parameters() if p.requires_grad], True
    raise ValueError(f"Unknown arm: {arm}")


def run_arm(
    arm: str,
    *,
    seed: int,
    dense_dir: pathlib.Path,
    engram_dir: pathlib.Path,
    old_val_batches: list[Any],
    new_val_batches: list[Any],
    new_train_arr: np.ndarray,
    vocab: int,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    table_lr_mult: float,
    lora_rank: int,
    device: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cuda = torch.cuda.is_available() and device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    torch.manual_seed(seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    model, dense_params, use_table = configure_arm(arm, dense_dir, engram_dir, lora_rank=lora_rank)
    model = model.to(dev)
    old_val = [b.to(dev) for b in old_val_batches]
    new_val = [b.to(dev) for b in new_val_batches]

    def eval_batches(batches) -> float:
        was = model.training
        model.eval()
        tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for x in batches:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    lg = model(input_ids=x[:, :-1]).logits
                tot += F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        model.train(was)
        return float(tot) / max(1, len(batches))

    opt_dense = (
        torch.optim.AdamW(dense_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        if dense_params
        else None
    )
    opt_table = E.TableAdam(model) if use_table else None

    old_before = eval_batches(old_val)
    new_before = eval_batches(new_val)
    curve = [{"step": 0, "old_loss": round(old_before, 5), "new_loss": round(new_before, 5)}]

    rng = np.random.default_rng(seed + 1000)
    max_start = len(new_train_arr) - seq_len - 1
    eval_points = {max(1, int(round(steps * f))) for f in (0.25, 0.5, 0.75, 1.0)}
    t0 = time.monotonic()
    model.train()
    for step in range(1, steps + 1):
        # Cosine decay over adaptation steps
        prog = (step - 1) / max(1, steps - 1) if steps > 1 else 1.0
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        starts = rng.integers(0, max_start, size=bs)
        x = torch.from_numpy(np.stack([new_train_arr[s : s + seq_len].astype(np.int64) for s in starts])).to(dev)

        if opt_dense is not None:
            for g in opt_dense.param_groups:
                g["lr"] = cur_lr
            opt_dense.zero_grad(set_to_none=True)
        if opt_table is not None:
            opt_table.zero_grad()

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
            lg = model(input_ids=x[:, :-1]).logits
            loss = F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if opt_dense is not None:
                scaler.unscale_(opt_dense)
                torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
                scaler.step(opt_dense)
            if opt_table is not None:
                opt_table.step(cur_lr * table_lr_mult, scaler=scaler)
            scaler.update()
        else:
            loss.backward()
            if opt_dense is not None:
                torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
                opt_dense.step()
            if opt_table is not None:
                opt_table.step(cur_lr * table_lr_mult)

        if step in eval_points:
            ol = eval_batches(old_val)
            nl = eval_batches(new_val)
            curve.append({"step": step, "old_loss": round(ol, 5), "new_loss": round(nl, 5)})

    if cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.monotonic() - t0
    old_after = curve[-1]["old_loss"]
    new_after = curve[-1]["new_loss"]
    gain = new_before - new_after
    forgetting = old_after - old_before
    trainable_dense = sum(p.numel() for p in dense_params)
    trainable_table = int(model.table.weight.numel()) if use_table else 0
    return {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "adapt_tokens": steps * bs * seq_len,
        "trainable_dense_params": trainable_dense,
        "trainable_table_params": trainable_table,
        "old_loss_before": round(old_before, 5),
        "old_loss_after": round(old_after, 5),
        "forgetting": round(forgetting, 5),
        "new_loss_before": round(new_before, 5),
        "new_loss_after": round(new_after, 5),
        "new_domain_gain": round(gain, 5),
        "gain_over_forgetting": round(gain / max(forgetting, 1e-4), 3),
        "seconds": round(elapsed, 2),
        "peak_gpu_mb": int(torch.cuda.max_memory_allocated(dev) / 2**20) if cuda else 0,
        "curve": curve,
    }


def format_report(results: list[dict[str, Any]]) -> str:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)

    lines = [
        "# Experiment 3: Engram hashed tables as the fast learner (CLS continual adaptation)",
        "",
        "Lower `forgetting` (FineWeb-Edu held-out delta) and higher `new gain` (new-domain held-out drop) are better.",
        "",
        "| arm | dense trainable | table trainable | old before | old after | forgetting (+nat) | new before | new after | new gain (-nat) | gain / forget | sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        rs = by_arm.get(arm)
        if not rs:
            continue
        def avg(k: str) -> float:
            return sum(x[k] for x in rs) / len(rs)

        fg = avg("forgetting")
        gn = avg("new_domain_gain")
        ratio = gn / max(fg, 1e-4)
        lines.append(
            f"| {arm} | {rs[0]['trainable_dense_params']:,} | {rs[0]['trainable_table_params']:,} | "
            f"{avg('old_loss_before'):.4f} | {avg('old_loss_after'):.4f} | {fg:+.4f} | "
            f"{avg('new_loss_before'):.4f} | {avg('new_loss_after'):.4f} | {gn:+.4f} | "
            f"{ratio:.2f} | {avg('seconds'):.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=pathlib.Path, required=True, help="FineWeb-Edu 16k manifest.json")
    ap.add_argument("--dense-dir", type=pathlib.Path, required=True, help="Saved dense proxy checkpoint dir")
    ap.add_argument("--engram-dir", type=pathlib.Path, required=True, help="Saved Engram proxy checkpoint dir")
    ap.add_argument("--domain-jsonl", type=pathlib.Path, required=True, help="New-domain training JSONL (non-eval)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--table-lr-mult", type=float, default=5.0)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--val-batches", type=int, default=64)
    ap.add_argument("--max-domain-rows", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    vocab = int(man["tokenizer"]["vocab_size"])
    eos_id = int(man["tokenizer"]["eos_id"])
    tok_json = a.manifest.parent / str(man["tokenizer"]["file"])

    train_arr, val_arr = prepare_domain_tokens(
        a.domain_jsonl, tok_json, eos_id=eos_id, max_rows=a.max_domain_rows,
    )
    print(f"[cls] domain tokens: train={len(train_arr):,}, val={len(val_arr):,}", flush=True)

    vl = TL.TokenLoader(a.manifest, a.seq_len, 32, seed=1, split="val", holdout_last=1)
    old_val = [torch.from_numpy(vl.next_batch()) for _ in range(a.val_batches)]
    new_val = [torch.from_numpy(b) for b in sample_windows(val_arr, a.seq_len, 32, a.val_batches, seed=2)]

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            res = run_arm(
                arm, seed=seed, dense_dir=a.dense_dir, engram_dir=a.engram_dir,
                old_val_batches=old_val, new_val_batches=new_val, new_train_arr=train_arr,
                vocab=vocab, steps=a.steps, bs=a.bs, seq_len=a.seq_len,
                lr=a.lr, table_lr_mult=a.table_lr_mult, lora_rank=a.lora_rank, device=a.device,
            )
            results.append(res)
            print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)

    (a.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    md = format_report(results)
    (a.out / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
