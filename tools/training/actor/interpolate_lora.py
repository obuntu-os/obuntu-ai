#!/usr/bin/env python3
"""Zero-training-cost LoRA adapter interpolation (Experiment 2 control).

Linearly blends a shipped PEFT LoRA adapter (`--base-adapter`) with a newly trained adapter
(`--new-adapter`) over matching tensor keys:

    W_blend = (1 - alpha) * W_base + alpha * W_new

Runs on CPU in seconds. Lets us test whether blending alpha in {0.25, 0.5, 0.75} keeps most of a
new skill's gain while eliminating marginal regressions on guard suites before spending GPU hours
on an anchored retrain.

Averaging A and B directly is only meaningful when the new adapter was trained from the base adapter
(`--init-adapter`) with the same rank. For adapters trained independently, or with different ranks, use
`--space delta`: it blends the weight updates themselves,

    dW = (1 - alpha) * s_base * B_base @ A_base + alpha * s_new * B_new @ A_new

exactly, as one LoRA of rank r_base + r_new.

Usage:
    python3 tools/training/actor/interpolate_lora.py \
        --base-adapter ~/obuntu-models/actor-lite-shipped/lora \
        --new-adapter  ~/obuntu-models/actor-lite-distill/lora \
        --alphas 0.25,0.5,0.75 \
        --out ~/obuntu-models/actor-lite-blend
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys
from typing import Any


def load_adapter_weights(adapter_dir: pathlib.Path) -> tuple[dict[str, Any], str]:
    """Load PEFT adapter weights from safetensors (preferred) or PyTorch .bin."""
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file
        return load_file(str(st_path), device="cpu"), "safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        import torch
        return torch.load(bin_path, map_location="cpu", weights_only=True), "bin"
    raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {adapter_dir}")


def save_adapter_weights(weights: dict[str, Any], out_dir: pathlib.Path, fmt: str = "safetensors") -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "safetensors":
        from safetensors.torch import save_file
        p = out_dir / "adapter_model.safetensors"
        save_file(weights, str(p))
        return p
    import torch
    p = out_dir / "adapter_model.bin"
    torch.save(weights, p)
    return p


def blend_state_dicts(
    base_sd: dict[str, Any],
    new_sd: dict[str, Any],
    alpha: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Return `(blended_state_dict, diagnostics)` for `alpha in [0, 1]`.

    Raises ValueError if the two adapters have mismatched keys or tensor shapes.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    base_keys = set(base_sd.keys())
    new_keys = set(new_sd.keys())
    if base_keys != new_keys:
        only_base = sorted(base_keys - new_keys)[:5]
        only_new = sorted(new_keys - base_keys)[:5]
        raise ValueError(f"Adapter key mismatch: only_base={only_base}, only_new={only_new}")

    blended: dict[str, Any] = {}
    dot = 0.0
    norm_b2 = 0.0
    norm_n2 = 0.0
    diff2 = 0.0
    for k in sorted(base_sd.keys()):
        tb = base_sd[k]
        tn = new_sd[k]
        if tuple(tb.shape) != tuple(tn.shape):
            raise ValueError(f"Shape mismatch on {k}: {tuple(tb.shape)} vs {tuple(tn.shape)}")
        fb = tb.float()
        fn = tn.float()
        out = (1.0 - alpha) * fb + alpha * fn
        blended[k] = out.to(tb.dtype).contiguous()
        dot += float((fb * fn).sum())
        norm_b2 += float((fb * fb).sum())
        norm_n2 += float((fn * fn).sum())
        d = fn - fb
        diff2 += float((d * d).sum())

    denom = math.sqrt(norm_b2 * norm_n2)
    cos = dot / denom if denom > 0 else 0.0
    diag = {
        "alpha": float(alpha),
        "tensors": float(len(blended)),
        "cosine_sim": round(cos, 6),
        "base_l2": round(math.sqrt(norm_b2), 6),
        "new_l2": round(math.sqrt(norm_n2), 6),
        "delta_l2": round(math.sqrt(diff2), 6),
    }
    return blended, diag


def blend_deltas(base_sd: dict[str, Any], new_sd: dict[str, Any], alpha: float,
                 base_scale: float, new_scale: float) -> dict[str, Any]:
    """Exact blend of two LoRA weight updates by rank concatenation (result has scaling 1).

    `*_scale` is each adapter's own lora_alpha / r. Ranks may differ; the target modules may not.
    """
    import torch
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if set(base_sd) != set(new_sd):
        raise ValueError(f"Adapter key mismatch: {sorted(set(base_sd) ^ set(new_sd))[:5]}")
    out: dict[str, Any] = {}
    for k in sorted(base_sd):
        fb, fn = base_sd[k].float(), new_sd[k].float()
        if ".lora_A." in k:
            out[k] = torch.cat([fb, fn], dim=0).contiguous()
        elif ".lora_B." in k:
            out[k] = torch.cat([(1.0 - alpha) * base_scale * fb, alpha * new_scale * fn], dim=1).contiguous()
        else:
            raise ValueError(f"not a plain LoRA tensor: {k}")
    return out


def plain_scale(cfg: dict[str, Any]) -> float:
    """lora_alpha / r, refusing variants whose update is not simply scale * B @ A."""
    odd = [k for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save") if cfg.get(k)]
    if odd or cfg.get("bias", "none") != "none":
        raise ValueError(f"delta blending needs plain LoRA adapters, found {odd or 'bias'}")
    return cfg["lora_alpha"] / cfg["r"]


def blend_adapter_deltas(base_dir: pathlib.Path, new_dir: pathlib.Path, out_dir: pathlib.Path,
                         alpha: float) -> dict[str, Any]:
    cb, cn = (json.loads((d / "adapter_config.json").read_text()) for d in (base_dir, new_dir))
    base_sd, fmt = load_adapter_weights(base_dir)
    new_sd, _ = load_adapter_weights(new_dir)
    blended = blend_deltas(base_sd, new_sd, alpha, plain_scale(cb), plain_scale(cn))
    copy_adapter_metadata(base_dir, out_dir)
    rank = cb["r"] + cn["r"]
    (out_dir / "adapter_config.json").write_text(json.dumps({**cb, "r": rank, "lora_alpha": rank}, indent=2) + "\n")
    save_adapter_weights(blended, out_dir, fmt=fmt)
    meta = {"base_adapter": str(base_dir), "new_adapter": str(new_dir), "format": fmt, "space": "delta",
            "alpha": alpha, "rank": rank, "tensors": len(blended)}
    (out_dir / "blend_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def copy_adapter_metadata(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    """Copy adapter_config.json and tokenizer files without copying raw weights."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    skip = {"adapter_model.safetensors", "adapter_model.bin"}
    for item in src_dir.iterdir():
        if item.is_file() and item.name not in skip:
            shutil.copy2(item, dst_dir / item.name)


def blend_adapters(
    base_dir: pathlib.Path,
    new_dir: pathlib.Path,
    out_dir: pathlib.Path,
    alpha: float,
) -> dict[str, Any]:
    base_sd, fmt = load_adapter_weights(base_dir)
    new_sd, _ = load_adapter_weights(new_dir)
    blended, diag = blend_state_dicts(base_sd, new_sd, alpha)
    copy_adapter_metadata(base_dir, out_dir)
    save_adapter_weights(blended, out_dir, fmt=fmt)
    meta = {
        "base_adapter": str(base_dir),
        "new_adapter": str(new_dir),
        "format": fmt,
        **diag,
    }
    (out_dir / "blend_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-adapter", type=pathlib.Path, required=True, help="Shipped LoRA adapter directory")
    ap.add_argument("--new-adapter", type=pathlib.Path, required=True, help="Candidate LoRA adapter directory")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory")
    ap.add_argument("--alphas", default="0.25,0.5,0.75", help="Comma-separated blend weights on --new-adapter")
    ap.add_argument("--space", choices=["factors", "delta"], default="factors",
                    help="factors = average A and B (new adapter continued from base); delta = exact weight-update blend")
    a = ap.parse_args(argv)

    alphas = [float(x.strip()) for x in a.alphas.split(",") if x.strip()]
    results = []
    for alpha in alphas:
        sub = a.out if len(alphas) == 1 else a.out / f"alpha_{alpha:g}"
        res = (blend_adapter_deltas if a.space == "delta" else blend_adapters)(a.base_adapter, a.new_adapter, sub, alpha)
        results.append(res)
        print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
