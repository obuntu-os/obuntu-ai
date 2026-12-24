#!/usr/bin/env python3
"""Ultra-low-bit QAT proxy benchmark: BitNet b1.58 (ternary) and ParetoQ 2-bit STE vs bf16.

Tests whether native quantization-aware training recovers small-model quality below 4-bit where
post-training quantization degrades (`docs/models/efficiency-roadmap.md`):
  - bf16          standard full-precision linear layers (control)
  - paretoq-2bit  symmetric 2-bit 4-level grid {-1.5, -0.5, +0.5, +1.5} with learnable/absmean scale + STE
  - bitnet-1.58   BitNet b1.58 ternary weights {-1, 0, +1} (absmean scale) + per-token 8-bit activation quant + STE

Embeddings and `lm_head` stay in fp16/bf16 (standard for both BitNet b1.58 and ParetoQ). Supports
continued-training QAT from a pretrained 6-layer Llama proxy or training from scratch.

Usage:
    python3 tools/training/scratch/qat_experiment.py \
        --manifest ~/obuntu-models/engram-proxy/shards16k/manifest.json \
        --pretrained ~/obuntu-models/engram-proxy/ondevice/dense/seed0/dense \
        --out ~/obuntu-models/qat-proxy \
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
import token_loader as TL  # noqa: E402

ALL_ARMS = ("bf16", "paretoq-2bit", "bitnet-1.58")

BITS_PER_WEIGHT = {
    "bf16": 16.0,
    "paretoq-2bit": 2.0,
    "bitnet-1.58": 1.585,
}


def estimate_weight_bytes(embed_params: int, linear_params: int, other_params: int, mode: str) -> dict[str, Any]:
    """Theoretical packed weight footprint: quantized decoder linear layers + fp16 embed/norms."""
    if mode not in BITS_PER_WEIGHT:
        raise ValueError(f"Unknown QAT mode: {mode}")
    lin_bits = BITS_PER_WEIGHT[mode]
    lin_bytes = int(math.ceil(linear_params * lin_bits / 8.0))
    embed_bytes = embed_params * 2  # fp16 embeddings
    other_bytes = other_params * 2
    total_bytes = lin_bytes + embed_bytes + other_bytes
    total_params = max(1, embed_params + linear_params + other_params)
    return {
        "mode": mode,
        "linear_bits": lin_bits,
        "linear_bytes": lin_bytes,
        "embed_bytes": embed_bytes,
        "total_bytes": total_bytes,
        "effective_bits_per_param": round((total_bytes * 8.0) / total_params, 3),
    }


def _build_torch_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def quantize_bitnet_158(w: torch.Tensor) -> torch.Tensor:
        """Ternary absmean quantization {-1, 0, +1} * gamma with STE."""
        gamma = w.detach().abs().mean().clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
        return w + (w_q - w).detach()

    def quantize_paretoq_2bit(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Symmetric 2-bit 4-level grid {-1.5, -0.5, +0.5, +1.5} * s with LSQ/ParetoQ gradient-scaled STE."""
        gs = 1.0 / math.sqrt(max(1, w.numel()) * 1.5)
        s_raw = scale.abs().clamp(min=1e-5)
        s = s_raw.detach() + (s_raw - s_raw.detach()) * gs
        u = w / s
        q_idx = torch.clamp(torch.floor(u + 2.0), 0.0, 3.0) - 1.5
        u_ste = u + (q_idx - u).detach()
        return u_ste * s

    def quantize_act_int8_per_token(x: torch.Tensor) -> torch.Tensor:
        """Per-token absmax 8-bit activation quantization [-127, 127] with STE (BitNet b1.58)."""
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
        return x + (x_q - x).detach()

    class QuantLinear(nn.Module):
        """Drop-in nn.Linear wrapper applying STE ultra-low-bit QAT."""

        def __init__(self, base: nn.Linear, mode: str):
            super().__init__()
            if mode not in ("paretoq-2bit", "bitnet-1.58"):
                raise ValueError(f"Unsupported QuantLinear mode: {mode}")
            self.mode = mode
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.weight = nn.Parameter(base.weight.detach().clone())
            self.bias = nn.Parameter(base.bias.detach().clone()) if base.bias is not None else None
            if mode == "paretoq-2bit":
                # Initialise step size so +/-1.5*s spans ~2x absmean of the pretrained/init weights
                init_s = float(base.weight.detach().abs().mean().clamp(min=1e-4)) * (2.0 / 1.5)
                self.scale = nn.Parameter(torch.tensor(init_s, dtype=torch.float32))
            else:
                self.register_parameter("scale", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.mode == "bitnet-1.58":
                xq = quantize_act_int8_per_token(x)
                wq = quantize_bitnet_158(self.weight).to(xq.dtype)
                b = self.bias.to(xq.dtype) if self.bias is not None else None
                return F.linear(xq, wq, b)
            wq = quantize_paretoq_2bit(self.weight, self.scale).to(x.dtype)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, wq, b)

    def convert_llama_to_qat(lm, mode: str) -> tuple[int, int]:
        """Replace decoder block Linear layers with QuantLinear; return `(n_replaced, linear_params)`."""
        if mode == "bf16":
            lin_params = sum(
                p.numel()
                for layer in lm.model.layers
                for m in layer.modules()
                if isinstance(m, nn.Linear)
                for p in (m.weight,)
            )
            return 0, lin_params
        replaced = 0
        lin_params = 0
        target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        for layer in lm.model.layers:
            for container in (layer.self_attn, layer.mlp):
                for name in target_names:
                    mod = getattr(container, name, None)
                    if isinstance(mod, nn.Linear):
                        lin_params += mod.weight.numel()
                        setattr(container, name, QuantLinear(mod, mode))
                        replaced += 1
        return replaced, lin_params

    return QuantLinear, convert_llama_to_qat, quantize_bitnet_158, quantize_paretoq_2bit


def __getattr__(name: str):
    if name in ("QuantLinear", "convert_llama_to_qat", "quantize_bitnet_158", "quantize_paretoq_2bit"):
        objs = _build_torch_classes()
        for k, v in zip(("QuantLinear", "convert_llama_to_qat", "quantize_bitnet_158", "quantize_paretoq_2bit"), objs):
            globals()[k] = v
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_arm(
    arm: str,
    *,
    seed: int,
    pretrained_dir: pathlib.Path,
    manifest: pathlib.Path,
    val_batches: list[Any],
    vocab: int,
    steps: int,
    bs: int,
    seq_len: int,
    peak_lr: float,
    device: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import LlamaForCausalLM

    convert_fn = __getattr__("convert_llama_to_qat")
    cuda = torch.cuda.is_available() and device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    torch.manual_seed(seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    hf_dir = pretrained_dir / "hf-pretrained" if (pretrained_dir / "hf-pretrained").is_dir() else pretrained_dir
    lm = LlamaForCausalLM.from_pretrained(hf_dir)
    embed_params = lm.model.embed_tokens.weight.numel()
    replaced, lin_params = convert_fn(lm, arm)
    total_params = sum(p.numel() for p in lm.parameters())
    other_params = max(0, total_params - embed_params - lin_params)
    size_est = estimate_weight_bytes(embed_params, lin_params, other_params, arm)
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

    val_before = eval_val()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": 0.01},
            {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=peak_lr, betas=(0.9, 0.95),
    )

    loader = TL.TokenLoader(manifest, seq_len, bs, seed=seed + 700, holdout_last=1)
    warmup = max(1, int(round(steps * 0.1)))
    eval_points = {max(1, int(round(steps * f))) for f in (0.25, 0.5, 0.75, 1.0)}
    curve = [{"step": 0, "val_loss": round(val_before, 5)}]

    t0 = time.monotonic()
    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = peak_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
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
            curve.append({"step": step, "val_loss": round(eval_val(), 5)})

    if cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.monotonic() - t0
    tokens = steps * bs * seq_len
    return {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "tokens": tokens,
        "quant_layers": replaced,
        "val_loss_before": round(val_before, 5),
        "val_loss_after": curve[-1]["val_loss"],
        "weight_footprint": size_est,
        "seconds": round(elapsed, 2),
        "tokens_per_s": round(tokens / max(1e-6, elapsed)),
        "peak_gpu_mb": int(torch.cuda.max_memory_allocated(dev) / 2**20) if cuda else 0,
        "curve": curve,
    }


def format_report(results: list[dict[str, Any]]) -> str:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    base_by_seed = {r["seed"]: r["val_loss_after"] for r in by_arm.get("bf16", [])}
    lines = [
        "# Ultra-low-bit QAT proxy results (ParetoQ 2-bit & BitNet b1.58 vs bf16)",
        "",
        "| arm | linear bits | packed total MB | eff bits/param | val before | val after | vs bf16 | tok/s | sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        rs = by_arm.get(arm)
        if not rs:
            continue
        wf = rs[0]["weight_footprint"]
        mb = wf["total_bytes"] / (1024 * 1024)
        mb_s = f"{mb:.2f}"
        vb = sum(x["val_loss_before"] for x in rs) / len(rs)
        va = sum(x["val_loss_after"] for x in rs) / len(rs)
        diffs = [x["val_loss_after"] - base_by_seed[x["seed"]] for x in rs if x["seed"] in base_by_seed]
        vs = "-" if arm == "bf16" or not diffs else f"{sum(diffs)/len(diffs):+.4f}"
        lines.append(
            f"| {arm} | {wf['linear_bits']:.3g} | {mb_s} | {wf['effective_bits_per_param']:.2f} | "
            f"{vb:.4f} | {va:.4f} | {vs} | {sum(x['tokens_per_s'] for x in rs)/len(rs):.0f} | "
            f"{sum(x['seconds'] for x in rs)/len(rs):.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--pretrained", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--peak-lr", type=float, default=5e-4)
    ap.add_argument("--val-batches", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    vocab = int(man["tokenizer"]["vocab_size"])
    vl = TL.TokenLoader(a.manifest, a.seq_len, 32, seed=1, split="val", holdout_last=1)
    val_batches = [torch.from_numpy(vl.next_batch()) for _ in range(a.val_batches)]

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            res = run_arm(
                arm, seed=seed, pretrained_dir=a.pretrained, manifest=a.manifest,
                val_batches=val_batches, vocab=vocab, steps=a.steps, bs=a.bs,
                seq_len=a.seq_len, peak_lr=a.peak_lr, device=a.device,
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
