#!/usr/bin/env python3
"""GRPO (Group Relative Policy Optimization) with Exact Pixel-in-BBox Reward for Obuntu Vision Actor.

Instead of optimizing only next-token cross-entropy (SFT), this RLVR stage directly
optimizes exact GUI click accuracy on strictly decontaminated training screenshots
(e.g. Apache-2.0 xlangai/Jedi os_layout + component_v1_130k, MIT GroundCUA train apps):

  For each (image, instruction, gt_bbox) training example:
    1. Sample G candidate click responses `(x_i, y_i)` from the current LoRA policy.
    2. Compute verifiable geometric reward R_i:
         - +1.0 if (x_i, y_i) lies strictly inside gt_bbox
         - +0.3 * exp(-4.0 * normalized_center_distance) smooth spatial shaping
         - +0.2 valid (x, y) coordinate format (-0.5 if malformed/unparseable)
    3. Compute group-normalized advantage A_i = (R_i - mean(R)) / (std(R) + eps).
    4. Update LoRA parameters via REINFORCE/GRPO policy gradient with KL penalty against
       the frozen SFT reference (adapter-disabled or initial checkpoint).

Strictly refuses any directory carrying an `.EVAL_ONLY` marker.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import signal
import sys
import threading
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import bench_industry as BI  # noqa: E402
from gpu_meter import fused_adamw_kwargs, prefetch  # noqa: E402


def compute_grounding_reward(
    reply: str,
    bbox_norm: tuple[float, float, float, float],
    width: int = 1000,
    height: int = 1000,
    reward_mode: str = "exp",
) -> tuple[float, bool]:
    """Compute verifiable geometric reward and exact inside-box hit flag.

    `bbox_norm` is (x0, y0, x1, y1) normalized to [0, 1].
    `reward_mode`:
      - "exp"      : 0.2 format + 1.0 hit + 0.3 * exp(-4 * dist) in [-0.5, 1.5]
      - "gaussian" : GUI-G2 box-scaled Gaussian shaping so small icons pull tightly toward center
                     (0.2 format + 1.0 hit + 0.25 * exp(-0.5*((dx/rx)^2+(dy/ry)^2)) + 0.15 * exp(-4*dist))
    """
    pt = BI.parse_point_1000(reply, width, height)
    if pt is None:
        return -0.5, False
    px, py = pt[0] / max(1, width), pt[1] / max(1, height)
    x0, y0, x1, y1 = bbox_norm
    hit = (x0 <= px <= x1) and (y0 <= py <= y1)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    dist = math.hypot(px - cx, py - cy)
    if reward_mode == "gaussian":
        rx = max(0.02, 0.5 * (x1 - x0))
        ry = max(0.02, 0.5 * (y1 - y0))
        dx = (px - cx) / rx
        dy = (py - cy) / ry
        gauss = 0.25 * math.exp(-0.5 * (dx * dx + dy * dy))
        far = 0.15 * math.exp(-4.0 * dist)
        reward = 0.2 + (1.0 if hit else 0.0) + gauss + far
    else:
        prox = 0.3 * math.exp(-4.0 * dist)
        reward = 0.2 + (1.0 if hit else 0.0) + prox
    return round(reward, 5), hit


def group_advantages(rewards: list[float], eps: float = 1e-4, scale: str = "std") -> list[float]:
    """Group-relative advantages; zero for every rollout if all rewards are identical.

    scale="std" is vanilla GRPO (divide by the group std). scale="none" is Dr. GRPO
    (arXiv 2503.20783): the std division over-weights groups that are nearly all right or wrong.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    if scale == "none":
        return [r - mean for r in rewards]
    return [(r - mean) / (std + eps) for r in rewards]


def completion_valid_length(tokens: list[int], stop_ids: set[int]) -> int:
    """Tokens of a sampled completion that count: up to and including the first stop token.

    `generate` pads shorter completions in a group after EOS; those pads are not the policy's
    choices and must not enter the log-prob, KL or loss.
    """
    for i, t in enumerate(tokens):
        if t in stop_ids:
            return i + 1
    return len(tokens)


def aggregate_logp(logp: list[float] | Any, n_valid: int, mode: str, max_new_tokens: int) -> Any:
    """Per-completion objective weight. "seq-mean": mean over valid tokens (vanilla GRPO).
    "token-sum": sum over valid tokens / fixed max_new_tokens (Dr. GRPO; no length bias)."""
    valid = logp[:n_valid]
    total = sum(valid) if isinstance(valid, list) else valid.sum()
    if mode == "token-sum":
        return total / max(1, max_new_tokens)
    return total / max(1, n_valid)


def parse_jedi_xywh_box(text: str, img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """Parse Jedi os_layout `(x, y, w, h)` pixel box into normalized `(x0, y0, x1, y1)`."""
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text or "")]
    if len(nums) < 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, bw, bh = nums[0], nums[1], nums[2], nums[3]
    if bw <= 0 or bh <= 0:
        return None
    x0 = max(0.0, min(1.0, x / img_w))
    y0 = max(0.0, min(1.0, y / img_h))
    x1 = max(0.0, min(1.0, (x + bw) / img_w))
    y1 = max(0.0, min(1.0, (y + bh) / img_h))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def load_jedi_os_layout_train(jedi_root: pathlib.Path, limit: int = 4000, seed: int = 42) -> list[dict[str, Any]]:
    """Load strictly non-eval Ubuntu Linux OS layout grounding rows from Apache-2.0 xlangai/Jedi."""
    if (jedi_root / ".EVAL_ONLY").exists():
        raise SystemExit(f"Refusing to load .EVAL_ONLY dir: {jedi_root}")
    jl = jedi_root / "datasets" / "layout" / "os_layout_v1_grounding" / "os_layout_v1_grounding_training_data_qwen25_split.jsonl"
    img_dir = jedi_root / "extracted" / "os_layout"
    if not jl.is_file() or not img_dir.is_dir():
        return []
    from PIL import Image

    rows: list[dict[str, Any]] = []
    size_cache: dict[str, tuple[int, int]] = {}
    with jl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            img_name = pathlib.Path(str(r.get("image") or r.get("img_filename") or "")).name
            img_p = img_dir / img_name
            if not img_p.is_file():
                continue
            if img_name not in size_cache:
                with Image.open(img_p) as im_hdr:
                    size_cache[img_name] = im_hdr.size
            w_img, h_img = size_cache[img_name]

            convs = r.get("conversations") or []
            for ci in range(len(convs) - 1):
                c_h, c_g = convs[ci], convs[ci + 1]
                if c_h.get("from") not in ("human", "user") or c_g.get("from") not in ("gpt", "assistant"):
                    continue
                instr = re.sub(r"<image>\s*", "", str(c_h.get("value") or "")).strip()
                gpt_msg = str(c_g.get("value") or "").strip()
                if not instr or not gpt_msg:
                    continue
                if len(instr) > 360:
                    instr = instr[:360].rsplit(" ", 1)[0]
                bbox = parse_jedi_xywh_box(gpt_msg, w_img, h_img)
                if bbox is None:
                    continue
                rows.append({"image": img_p, "instruction": instr, "bbox": bbox})
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit]


def load_rows_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Rows from tools/datasets/groundcua_it.py: image, instruction, bbox (0..1 of the view), view (pixel crop or null)."""
    if any((d / m).exists() for d in path.resolve().parents for m in (".EVAL_ONLY", "EVAL_ONLY")):
        raise SystemExit(f"Refusing to train on an EVAL_ONLY file: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"image": pathlib.Path(r["image"]), "instruction": r["instruction"],
                         "bbox": tuple(r["bbox"]), "view": r.get("view")})
    return rows


def unanimous(hits: list[int]) -> bool:
    """All rollouts hit (nothing to learn) or all missed (too hard, ambiguous or mislabelled)."""
    return bool(hits) and len(set(hits)) == 1


def lr_multiplier(update_idx: int, total_updates: int, warmup_steps: int = 0, min_lr_ratio: float = 1.0) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio` (constant 1.0 when defaults used)."""
    if warmup_steps > 0 and update_idx < warmup_steps:
        return max(1e-3, (update_idx + 1) / float(warmup_steps))
    if min_lr_ratio >= 1.0 or total_updates <= warmup_steps:
        return 1.0
    progress = min(1.0, max(0.0, (update_idx - warmup_steps) / float(max(1, total_updates - warmup_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class AdapterEMA:
    """FP32 exponential moving average over trainable LoRA parameters (tiny memory footprint)."""

    def __init__(self, named_params: list[tuple[str, Any]], decay: float) -> None:
        import torch

        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, Any] = {
            name: p.detach().float().cpu().clone() for name, p in named_params if p.requires_grad
        }
        self._torch = torch

    def step(self, named_params: list[tuple[str, Any]]) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (8.0 + self.updates))
        with self._torch.no_grad():
            for name, p in named_params:
                if name in self.shadow:
                    self.shadow[name].mul_(d).add_(p.detach().float().cpu(), alpha=1.0 - d)

    def copy_to(self, named_params: list[tuple[str, Any]]) -> None:
        with self._torch.no_grad():
            for name, p in named_params:
                if name in self.shadow:
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))


def filter_rollout_group(
    rollouts: list[dict[str, Any]],
    *,
    group_size: int | None = None,
    min_valid_frac: float = 0.5,
) -> list[dict[str, Any]] | None:
    """GLM-5 §4 RL hygiene: drop crashed/stale rollouts; pad if strictly > min_valid_frac are valid, else drop group.

    Each rollout dict may carry:
      - `valid`: bool (default True; False when the sandbox crashed, timed out, or returned malformed/empty output)
      - `stale`: bool (default False; True when generated by a policy version older than the staleness window)
    """
    if not rollouts:
        return None
    target = int(group_size) if group_size is not None else len(rollouts)
    if target <= 0:
        return None
    valid = [r for r in rollouts if r.get("valid", True) and not r.get("stale", False)]
    if len(valid) <= target * float(min_valid_frac):
        return None
    if len(valid) >= target:
        return valid[:target]
    padded = list(valid)
    idx = 0
    while len(padded) < target:
        padded.append(dict(valid[idx % len(valid)], _padded=True))
        idx += 1
    return padded


def token_importance_mask(logp_pi: Any, logp_rollout: Any, clip_eps: float = 0.2) -> Any:
    """GLM-5 §4 off-policy token mask: keep tokens whose rollout/train ratio exp(logp_pi - logp_rollout)
    lies inside [1 - clip_eps, 1 + clip_eps]. Works on Python float lists and PyTorch tensors."""
    lo, hi = 1.0 - float(clip_eps), 1.0 + float(clip_eps)
    if isinstance(logp_pi, list):
        out: list[float] = []
        for lp, lr in zip(logp_pi, logp_rollout):
            ratio = math.exp(max(-50.0, min(50.0, float(lp) - float(lr))))
            out.append(1.0 if lo <= ratio <= hi else 0.0)
        return out
    import torch

    ratio = torch.exp((logp_pi - logp_rollout).clamp(-50.0, 50.0))
    return ((ratio >= lo) & (ratio <= hi)).to(logp_pi.dtype)


def masked_aggregate_logp(
    logp_pi: Any,
    n_valid: int,
    mode: str,
    max_new_tokens: int,
    *,
    logp_rollout: Any | None = None,
    clip_eps: float = 0.0,
) -> Any:
    """`aggregate_logp` with optional GLM-5 token-ratio masking when rollout logprobs are available."""
    if logp_rollout is None or clip_eps <= 0.0:
        return aggregate_logp(logp_pi, n_valid, mode, max_new_tokens)
    valid_pi = logp_pi[:n_valid]
    valid_ro = logp_rollout[:n_valid]
    mask = token_importance_mask(valid_pi, valid_ro, clip_eps=clip_eps)
    if isinstance(valid_pi, list):
        kept = sum(mask)
        if kept <= 0:
            return 0.0
        total = sum(v * m for v, m in zip(valid_pi, mask))
        return total / max(1, max_new_tokens) if mode == "token-sum" else total / kept
    kept = mask.sum().clamp(min=1.0)
    total = (valid_pi * mask).sum()
    if mode == "token-sum":
        return total / max(1, max_new_tokens)
    return total / kept


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="mPLUG/GUI-Owl-1.5-4B-Instruct")
    ap.add_argument("--adapter", required=True, help="Starting SFT LoRA adapter directory")
    ap.add_argument("--jedi-dir", type=pathlib.Path, help="Local Apache-2.0 Jedi directory")
    ap.add_argument("--rows-jsonl", type=pathlib.Path,
                    help="train.jsonl from tools/datasets/groundcua_it.py, used instead of --jedi-dir")
    ap.add_argument("--skip-unanimous", action="store_true",
                    help="no update from a prompt whose rollouts all hit or all miss (saves the update's time too)")
    ap.add_argument("--accum", type=int, default=1, help="informative prompts per optimizer step")
    ap.add_argument("--budget-min", type=float, default=0, help="stop and save after this many minutes (0 = no limit)")
    ap.add_argument("--save-every", type=int, default=0, help="also save the adapter every N prompts")
    ap.add_argument("--min-pixels", type=int, default=0,
                    help="processor min_pixels (0 = its default); llama-server --image-min-tokens 1024 is 1048576")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output GRPO LoRA adapter directory")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmup-steps", type=int, default=0, help="linear LR warmup over first N optimizer updates")
    ap.add_argument("--min-lr-ratio", type=float, default=1.0, help="cosine LR floor ratio (1.0 = constant LR)")
    ap.add_argument("--est-updates", type=int, default=150, help="expected optimizer updates for cosine decay horizon")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA decay for trainable LoRA weights (0 = disabled; e.g. 0.985 saves EMA to --out and raw to --out/raw)")
    ap.add_argument("--shuffle", action="store_true", help="shuffle training rows each pass (recommended for multi-app mixes)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--adv-scale", choices=["std", "none"], default="std",
                    help="std = vanilla GRPO; none = Dr. GRPO (no std division)")
    ap.add_argument("--loss-agg", choices=["seq-mean", "token-sum"], default="seq-mean",
                    help="seq-mean = vanilla GRPO; token-sum = Dr. GRPO (no length normalisation)")
    ap.add_argument("--reward-mode", choices=["exp", "gaussian"], default="exp",
                    help="exp = original exp(-4*dist); gaussian = GUI-G2 box-scaled Gaussian shaping")
    ap.add_argument("--gen-batch", type=int, default=2,
                    help="rollout generation micro-batch size (2 fits 4B QLoRA and 2B bf16 on 8 GB)")
    ap.add_argument("--min-valid-frac", type=float, default=0.5,
                    help="GLM-5 RL hygiene: drop a group unless strictly more than this share of rollouts are valid")
    ap.add_argument("--ratio-clip-eps", type=float, default=0.0,
                    help="GLM-5 RL hygiene: mask tokens whose train/rollout prob ratio falls outside [1-eps, 1+eps] (0 = off)")
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--max-pixels", type=int, default=960 * 540,
                    help="processor max_pixels for rollouts; inference runs at ~1.35M (train_actor default), "
                         "the old 960x540 default optimises a resolution the model is not used at")
    ap.add_argument("--thumb", type=int, default=1280, help="long-edge cap applied to the screenshot before the processor")
    ap.add_argument("--rows", type=int, default=0, help="Jedi rows to load (0 = max(2 x steps, 2000))")
    a = ap.parse_args(argv)
    if bool(a.jedi_dir) == bool(a.rows_jsonl):
        ap.error("give exactly one of --jedi-dir and --rows-jsonl")

    # No per-step torch.cuda.empty_cache() any more: expandable segments keep the generate/train phase
    # switches from fragmenting the caching allocator instead (must be set before the first CUDA call).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if a.rows_jsonl:
        train_rows = load_rows_jsonl(a.rows_jsonl)
        train_rows = train_rows[: a.rows] if a.rows else train_rows
    else:
        train_rows = load_jedi_os_layout_train(a.jedi_dir, limit=a.rows or max(a.steps * 2, 2000), seed=a.seed)
    if not train_rows:
        raise SystemExit(f"No training rows loaded from {a.rows_jsonl or a.jedi_dir}")
    if a.shuffle:
        random.Random(a.seed).shuffle(train_rows)
    print(f"[grpo] loaded {len(train_rows)} rows from {a.rows_jsonl or a.jedi_dir} (shuffle={a.shuffle})", flush=True)

    px_kw = {"min_pixels": a.min_pixels} if a.min_pixels else {}
    proc = AutoProcessor.from_pretrained(a.base, max_pixels=a.max_pixels, **px_kw)
    qcfg = None
    if a.qlora:
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base_model = AutoModelForImageTextToText.from_pretrained(
        a.base, quantization_config=qcfg, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, a.adapter, is_trainable=True)
    model.config.use_cache = False
    gc_kw = {"gradient_checkpointing_kwargs": {"use_reentrant": False}}   # non-reentrant: no warning, no recompute quirks
    model.gradient_checkpointing_enable(**gc_kw)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=a.lr, weight_decay=0.0,
                            **fused_adamw_kwargs([p for _, p in trainable_named]))
    ema = AdapterEMA(trainable_named, a.ema_decay) if a.ema_decay > 0 else None

    tok = getattr(proc, "tokenizer", proc)
    stop_ids = {int(t) for t in (tok.eos_token_id, tok.pad_token_id) if t is not None}
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stop_ids |= {int(t) for t in (gen_eos if isinstance(gen_eos, (list, tuple)) else [gen_eos]) if t is not None}

    t0 = time.monotonic()
    hit_hist: list[int] = []
    rew_hist: list[float] = []
    mean_hist: list[float] = []
    updated = pending = skipped = all_hit = all_miss = mixed_cnt = 0
    step = 0
    stop_requested = False

    def _on_term(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_term)

    def optimizer_step() -> None:
        nonlocal updated, pending
        mult = lr_multiplier(updated, a.est_updates, a.warmup_steps, a.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = a.lr * mult
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            ema.step(trainable_named)
        updated, pending = updated + 1, 0

    proc_lock = threading.Lock()    # the prefetch thread and the main thread (decode) share one tokenizer

    def prep(step: int):
        """Image decode + thumbnail + processor for one step, on CPU (pinned), run one step ahead."""
        epoch = (step - 1) // len(train_rows)
        idx = (step - 1) % len(train_rows)
        if a.shuffle and epoch > 0:
            perm = list(range(len(train_rows)))
            random.Random(a.seed + epoch).shuffle(perm)
            row = train_rows[perm[idx]]
        else:
            row = train_rows[idx]
        im = Image.open(row["image"]).convert("RGB")
        if row.get("view"):
            im = im.crop(tuple(row["view"]))
        im.thumbnail((a.thumb, a.thumb))
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": im},
                {"type": "text", "text": BI.PROMPT_TMPL.format(instr=row["instruction"])},
            ],
        }]
        with proc_lock:
            prompt_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            cpu = proc(text=[prompt_txt], images=[im], return_tensors="pt")
        return step, row, {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in cpu.items()}

    # the next prompt is prepared in a background thread while this step's rollouts and update run
    for step, row, cpu_inp in prefetch(prep, range(1, a.steps + 1)):
        inp = {k: v.to(model.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in cpu_inp.items()}
        prompt_len = inp["input_ids"].shape[1]

        # 1. Sample G rollouts in micro-batches of 2 to keep peak VRAM < 6.5 GB on 8 GB GPUs
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        seqs: list[Any] = []
        rem = a.group_size
        with torch.no_grad():
            while rem > 0:
                mb = min(max(1, a.gen_batch), rem)
                g_out = model.generate(
                    **inp,
                    do_sample=True,
                    temperature=a.temp,
                    top_p=0.95,
                    max_new_tokens=a.max_new_tokens,
                    num_return_sequences=mb,
                )
                for gi in range(mb):
                    seqs.append(g_out[gi : gi + 1])
                rem -= mb
        model.config.use_cache = False
        model.gradient_checkpointing_enable(**gc_kw)

        # One device->host copy for the whole group (rows padded to a common length), instead of one
        # .tolist() / decode copy per completion.
        max_len = max(s.shape[1] for s in seqs)
        cpu_seqs = torch.cat([F.pad(s, (0, max_len - s.shape[1])) for s in seqs]).cpu()
        comp_ids = [cpu_seqs[gi, prompt_len:seqs[gi].shape[1]].tolist() for gi in range(len(seqs))]

        rewards: list[float] = []
        hits: list[int] = []
        for ids_c in comp_ids:
            with proc_lock:
                rep = proc.decode(ids_c, skip_special_tokens=True).strip()
            r_val, is_hit = compute_grounding_reward(rep, row["bbox"], reward_mode=a.reward_mode)
            rewards.append(r_val)
            hits.append(int(is_hit))
        hit_hist.append(max(hits))
        rew_hist.append(sum(rewards) / len(rewards))
        mean_hist.append(sum(hits) / len(hits))
        if all(h == 1 for h in hits):
            all_hit += 1
        elif all(h == 0 for h in hits):
            all_miss += 1
        else:
            mixed_cnt += 1
        if step % 20 == 0 or step == a.steps:
            n = min(100, len(hit_hist))
            print(
                f"[grpo] step={step}/{a.steps} updates={updated} skipped={skipped} "
                f"(hit100={all_hit} miss100={all_miss} mixed={mixed_cnt}) last{n}: "
                f"hit={sum(mean_hist[-n:])/n*100:.1f}% pass@{a.group_size}={sum(hit_hist[-n:])/n*100:.1f}% "
                f"mean_rew={sum(rew_hist[-n:])/n:.3f} ({(time.monotonic()-t0)/60:.1f}m)",
                flush=True,
            )
        if a.save_every and step % a.save_every == 0:
            model.save_pretrained(a.out)
        if stop_requested:
            print(f"[grpo] SIGTERM received; saving at step {step}", flush=True)
            break
        if a.budget_min and (time.monotonic() - t0) / 60 >= a.budget_min:
            print(f"[grpo] time budget reached at step {step}", flush=True)
            break

        advs = group_advantages(rewards, scale=a.adv_scale)
        if all(abs(x) < 1e-6 for x in advs) or (a.skip_unanimous and unanimous(hits)):
            skipped += 1
            continue

        # 2. Policy gradient update over group completions with KL anchor to base (adapter disabled)
        model.train()
        total_loss = torch.tensor(0.0, device=model.device)
        for gi, seq in enumerate(seqs):
            if abs(advs[gi]) < 1e-6:
                continue
            n_valid = completion_valid_length(comp_ids[gi], stop_ids)
            if n_valid <= 0:
                continue
            seq = seq[:, : prompt_len + n_valid]  # drop post-EOS padding from the forward too
            attn = torch.ones_like(seq)
            fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
            if "mm_token_type_ids" in inp:
                mm_t = inp["mm_token_type_ids"]
                pad_n = seq.shape[1] - mm_t.shape[1]
                if pad_n > 0:
                    mm_t = torch.cat([mm_t, torch.zeros((1, pad_n), dtype=mm_t.dtype, device=mm_t.device)], dim=1)
                fwd_kw["mm_token_type_ids"] = mm_t
            # Vocab logits only for the completion, not the ~1-2k image + prompt tokens.
            keep = n_valid + 1
            tgt = seq[:, prompt_len:]
            logits_pi = model(input_ids=seq, attention_mask=attn, logits_to_keep=keep, **fwd_kw).logits[:, :-1, :]
            logp_pi = F.log_softmax(logits_pi.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]

            pg_loss = -(advs[gi] * aggregate_logp(logp_pi, n_valid, a.loss_agg, a.max_new_tokens))
            if a.kl_beta > 0:
                with torch.no_grad(), model.disable_adapter():
                    logits_ref = model(input_ids=seq, attention_mask=attn, logits_to_keep=keep, **fwd_kw).logits[:, :-1, :]
                    logp_ref = F.log_softmax(logits_ref.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
                kl = (torch.exp(logp_ref - logp_pi) - (logp_ref - logp_pi) - 1.0).mean()
                pg_loss = pg_loss + a.kl_beta * kl
            (pg_loss / (a.group_size * a.accum)).backward()
            total_loss = total_loss + pg_loss.detach() / a.group_size

        pending += 1
        if pending >= a.accum:
            optimizer_step()

    if pending:
        optimizer_step()
    a.out.mkdir(parents=True, exist_ok=True)
    if ema is not None and ema.updates > 0:
        raw_dir = a.out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(raw_dir)
        ema.copy_to(trainable_named)
    model.save_pretrained(a.out)
    proc.save_pretrained(a.out)
    meta = {
        "base": a.base,
        "adapter": a.adapter,
        "steps": step,
        "skipped_steps": skipped,
        "all_hit_steps": all_hit,
        "all_miss_steps": all_miss,
        "mixed_steps": mixed_cnt,
        "accum": a.accum,
        "min_pixels": a.min_pixels,
        "updated_steps": updated,
        "group_size": a.group_size,
        "max_pixels": a.max_pixels,
        "thumb": a.thumb,
        "rows": len(train_rows),
        "adv_scale": a.adv_scale,
        "loss_agg": a.loss_agg,
        "reward_mode": a.reward_mode,
        "kl_beta": a.kl_beta,
        "lr": a.lr,
        "warmup_steps": a.warmup_steps,
        "min_lr_ratio": a.min_lr_ratio,
        "ema_decay": a.ema_decay,
        "shuffle": a.shuffle,
        "hit_first_100": round(sum(mean_hist[:100]) / max(1, len(mean_hist[:100])), 4),
        "hit_last_100": round(sum(mean_hist[-100:]) / max(1, len(mean_hist[-100:])), 4),
        "mean_reward": round(sum(rew_hist) / max(1, len(rew_hist)), 4),
        "minutes": round((time.monotonic() - t0) / 60.0, 1),
    }
    (a.out / "grpo_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[grpo] DONE:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
