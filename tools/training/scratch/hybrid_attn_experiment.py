#!/usr/bin/env python3
"""O(1) KV-cache hybrid attention proxy: Gated Linear Attention + periodic full GQA vs pure GQA.

Tests whether replacing most attention layers in our from-scratch small Llama (`S2-scratch` proxy)
with O(1)-state Gated Linear Attention (GLA; data-dependent decay gate + associative state
`S_t = g_t * S_{t-1} + k_t v_t^T`) while keeping periodic full GQA layers (e.g. 2:1 or 3:1)
preserves held-out language-modelling quality while cutting KV-cache RAM by 3-4x.

Usage:
    python3 tools/training/scratch/hybrid_attn_experiment.py \
        --manifest ~/obuntu-models/engram-proxy/shards16k/manifest.json \
        --out ~/obuntu-models/hybrid-attn-proxy \
        --seeds 0,1
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import growth_experiment as GE  # noqa: E402
import token_loader as TL  # noqa: E402
from wsd import WSD  # noqa: E402

ALL_ARMS = ("full-gqa", "hybrid-2to1")


def kv_cache_bytes(
    *,
    n_full_layers: int,
    n_linear_layers: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    kv_bytes_per_elem: int = 1,
    state_bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Compare growing O(L) KV cache bytes on full GQA layers vs constant O(1) recurrent state on linear layers."""
    full_bytes = n_full_layers * 2 * kv_heads * head_dim * seq_len * kv_bytes_per_elem
    # Recurrent state per linear layer: [heads, head_dim, head_dim] (independent of seq_len!)
    linear_bytes = n_linear_layers * heads * head_dim * head_dim * state_bytes_per_elem
    total = full_bytes + linear_bytes
    pure_full = (n_full_layers + n_linear_layers) * 2 * kv_heads * head_dim * seq_len * kv_bytes_per_elem
    return {
        "seq_len": seq_len,
        "full_kv_bytes": full_bytes,
        "linear_state_bytes": linear_bytes,
        "total_cache_bytes": total,
        "pure_gqa_bytes": pure_full,
        "compression_ratio": round(pure_full / max(1, total), 2),
    }


def linear_layer_indices(total_layers: int, full_every: int = 3) -> tuple[int, ...]:
    """Keep every `full_every`-th layer (1-indexed) as full GQA; convert all others to GLA.
    For 6 layers with `full_every=3`: linear = (0, 1, 3, 4), full GQA = (2, 5)."""
    if full_every < 1:
        raise ValueError("full_every must be >= 1")
    return tuple(i for i in range(total_layers) if (i + 1) % full_every != 0)


def _build_torch_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GatedLinearAttention(nn.Module):
        """Drop-in O(1)-state Gated Linear Attention replacing `LlamaAttention` on linear layers.

        Parallel training form over a sequence of length T (exact match to recurrent O(1) inference):
            S_t = g_t * S_{t-1} + phi(k_t)^T v_t
            y_t = phi(q_t) S_t
        where `g_t = sigmoid(W_g x_t)` is a per-head scalar forget gate in (0, 1) and
        `phi(z) = silu(z)` normalised per head for numerical stability.
        """

        def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5):
            super().__init__()
            if hidden_size % num_heads != 0:
                raise ValueError(f"hidden_size={hidden_size} not divisible by num_heads={num_heads}")
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.g_proj = nn.Linear(hidden_size, num_heads, bias=True)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_norm_w = nn.Parameter(torch.ones(self.head_dim))
            self.eps = eps
            # Bias forget gate toward retention (~0.9) at init so long dependencies start open
            nn.init.zeros_(self.g_proj.weight)
            nn.init.constant_(self.g_proj.bias, 2.2)

        def forward(self, hidden_states: torch.Tensor, **_kwargs):
            bsz, seqlen, _ = hidden_states.shape
            q = self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

            # Bounded feature map (L2-normalised SiLU) keeps recurrent state norms well-behaved
            q = F.normalize(F.silu(q.float()), dim=-1)
            k = F.normalize(F.silu(k.float()), dim=-1)
            vf = v.float()

            # Per-head log forget gate: log(sigmoid(g)) <= 0
            log_g = F.logsigmoid(self.g_proj(hidden_states).float()).transpose(1, 2)  # [B, H, T]
            csum = torch.cumsum(log_g, dim=-1)  # [B, H, T]
            # Causal decay matrix D[i, j] = exp(csum[i] - csum[j]) for j <= i, else 0
            diff = csum.unsqueeze(-1) - csum.unsqueeze(-2)  # [B, H, T, T]
            causal = torch.tril(torch.ones((seqlen, seqlen), device=hidden_states.device, dtype=torch.bool))
            decay = torch.where(causal, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))

            attn = torch.matmul(q, k.transpose(-1, -2)) * decay
            y = torch.matmul(attn, vf)  # [B, H, T, D]
            # Per-head RMSNorm before output projection (standard in GLA / Gated DeltaNet)
            rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = (y * rms * self.out_norm_w.float()).to(hidden_states.dtype)
            y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
            return self.o_proj(y), None

    def convert_llama_to_hybrid(lm, full_every: int = 3) -> tuple[int, ...]:
        lin_idx = linear_layer_indices(len(lm.model.layers), full_every=full_every)
        d = int(lm.config.hidden_size)
        h = int(lm.config.num_attention_heads)
        eps = float(getattr(lm.config, "rms_norm_eps", 1e-5))
        for i in lin_idx:
            lm.model.layers[i].self_attn = GatedLinearAttention(d, h, eps=eps)
        return lin_idx

    return GatedLinearAttention, convert_llama_to_hybrid


def __getattr__(name: str):
    if name in ("GatedLinearAttention", "convert_llama_to_hybrid"):
        gla, conv = _build_torch_classes()
        globals()["GatedLinearAttention"] = gla
        globals()["convert_llama_to_hybrid"] = conv
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_arm(
    arm: str,
    *,
    seed: int,
    manifest: pathlib.Path,
    val_batches: list[Any],
    vocab: int,
    eos_id: int,
    a: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    convert_fn = __getattr__("convert_llama_to_hybrid")
    cuda = torch.cuda.is_available() and a.device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    torch.manual_seed(seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    lm = GE.build_llama(vocab, eos_id, a, a.small_layers)
    lin_idx: tuple[int, ...] = ()
    if arm == "hybrid-2to1":
        lin_idx = convert_fn(lm, full_every=3)
    elif arm != "full-gqa":
        raise ValueError(f"Unknown arm: {arm}")

    n_params = sum(p.numel() for p in lm.parameters())
    kv_4k = kv_cache_bytes(
        n_full_layers=a.small_layers - len(lin_idx),
        n_linear_layers=len(lin_idx),
        heads=a.heads,
        kv_heads=a.kv_heads,
        head_dim=a.d // a.heads,
        seq_len=4096,
    )
    model = lm.to(dev)
    val = [b.to(dev) for b in val_batches]

    def eval_val() -> float:
        was = model.training
        model.eval()
        tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for x in val:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    lg = model(input_ids=x[:, :-1]).logits
                tot += F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        model.train(was)
        return float(tot) / max(1, len(val))

    per_step = a.bs * a.seq_len
    total_tokens = a.steps * per_step
    warmup = max(per_step, int(round(total_tokens * 0.05)) // per_step * per_step)
    sched = WSD(a.peak_lr, total_tokens, warmup, decay_frac=0.1)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=a.peak_lr, betas=(0.9, 0.95),
    )

    loader = TL.TokenLoader(manifest, a.seq_len, a.bs, seed=seed + 900, holdout_last=1)
    eval_points = {max(1, int(round(a.steps * f))) for f in (0.25, 0.5, 0.75, 1.0)}
    curve: list[dict[str, Any]] = []
    t0 = time.monotonic()
    model.train()
    for step in range(1, a.steps + 1):
        cur_lr = sched.lr_at((step - 1) * per_step)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x = torch.from_numpy(loader.next_batch()).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
            lg = model(input_ids=x[:, :-1]).logits
            loss = F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step in eval_points:
            curve.append({"step": step, "tokens": step * per_step, "val_loss": round(eval_val(), 5)})

    if cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.monotonic() - t0
    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "linear_layers": list(lin_idx),
        "full_layers": a.small_layers - len(lin_idx),
        "kv_cache_4k": kv_4k,
        "tokens": total_tokens,
        "val_loss": curve[-1]["val_loss"],
        "seconds": round(elapsed, 2),
        "tokens_per_s": round(total_tokens / max(1e-6, elapsed)),
        "peak_gpu_mb": int(torch.cuda.max_memory_allocated(dev) / 2**20) if cuda else 0,
        "curve": curve,
    }


def format_report(results: list[dict[str, Any]]) -> str:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    base_by_seed = {r["seed"]: r["val_loss"] for r in by_arm.get("full-gqa", [])}
    lines = [
        "# O(1) KV-cache Hybrid Gated Linear Attention vs Full GQA proxy",
        "",
        "| arm | params | full/linear layers | 4k cache KB | cache compression | val loss | vs full-gqa | tok/s | sec |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        rs = by_arm.get(arm)
        if not rs:
            continue
        kv = rs[0]["kv_cache_4k"]
        va = sum(x["val_loss"] for x in rs) / len(rs)
        diffs = [x["val_loss"] - base_by_seed[x["seed"]] for x in rs if x["seed"] in base_by_seed]
        vs = "-" if arm == "full-gqa" or not diffs else f"{sum(diffs)/len(diffs):+.4f}"
        fl = f"{rs[0]['full_layers']}/{len(rs[0]['linear_layers'])}"
        lines.append(
            f"| {arm} | {rs[0]['params']:,} | {fl} | {kv['total_cache_bytes']/1024:.1f} | "
            f"{kv['compression_ratio']:.2f}x | {va:.4f} | {vs} | "
            f"{sum(x['tokens_per_s'] for x in rs)/len(rs):.0f} | {sum(x['seconds'] for x in rs)/len(rs):.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--device", default="cuda")
    GE.add_config(ap)
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    vocab, eos_id = int(man["tokenizer"]["vocab_size"]), int(man["tokenizer"]["eos_id"])
    vl = TL.TokenLoader(a.manifest, a.seq_len, 32, seed=1, split="val", holdout_last=1)
    val_batches = [torch.from_numpy(vl.next_batch()) for _ in range(a.final_val_batches)]

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            res = run_arm(
                arm, seed=seed, manifest=a.manifest, val_batches=val_batches,
                vocab=vocab, eos_id=eos_id, a=a,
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
