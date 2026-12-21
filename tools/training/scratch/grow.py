#!/usr/bin/env python3
"""Model growth: train a small model, grow it, keep training.

Compute, not memory, limits how big a from-scratch model we can train. Growth spends the early part of the
budget on a cheap small model and the rest on the big one, which starts from the small model's weights instead
of random init (G_stack, arXiv 2405.15319; LiGO, arXiv 2303.00980; Net2Net, arXiv 1511.05641).

Operators (each returns `(new_model, GrowthInfo)`; the input model is left untouched):

    grow_llama_depth(model, num_layers, mode=..., new_block_scale=...)     HF LlamaForCausalLM (S2-scratch)
    grow_encoder_depth(model, layers, mode=..., new_block_scale=...)       obuntu-enc Encoder or MLM (model.py)
    grow_llama_width(model, hidden_size, intermediate_size=...)            HF LlamaForCausalLM, function-preserving

Depth `mode` (which trained layer each layer of the deeper model is initialised from; 6 -> 10 shown):
    stack       0 1 2 3 4 5 | 0 1 2 3      the trained stack repeated on top (G_stack / G_direct); added = the top copies
    interleave  0 0 1 1 2 3 3 4 4 5        every layer repeated in place; added = the second copy of a pair
    random      0 1 2 3 4 5 | r r r r      fresh random blocks on top (G_random, the control)

`new_block_scale` multiplies the residual-output projections of the ADDED blocks (Llama: o_proj and down_proj;
obuntu-enc v1: proj and fc2; obuntu-enc with sandwich norm: the post-norm gains).
    1.0  plain stacking: the deeper model computes a different function, loss jumps and recovers
    0.0  function-preserving: the added blocks start as the identity, so the grown model's outputs equal the
         small model's exactly (`GrowthInfo.exact`); the copied inner weights still get gradients
obuntu-enc v2 uses Attention Residuals (every block reads a softmax mix of all earlier states), so an added block
changes what later blocks read even when it outputs nothing: scale 0 is then only approximately preserving and
`exact` is False.

Width growth (Llama) appends residual dimensions, attention heads (head_dim and the heads/kv_heads ratio are
kept) and MLP units. Everything that WRITES into the new dimensions starts at zero and everything that READS
them starts random, so the outputs are unchanged and the new parameters still get gradients; RMSNorm gains and
eps are rescaled for the wider mean. Not offered for obuntu-enc: v1 LayerNorm subtracts the mean over all
dimensions, so zero-padding the stream is not function-preserving there.

Optimizer state: `carry_optimizer_state(old_opt, old_model, new_opt, new_model, info, how="copy" | "reset")`.
"copy" gives every parameter whose value was carried the Adam moments and step count of its source parameter
(leading-corner copy for widened tensors); parameters that were zeroed, rescaled or freshly initialised start
with fresh state. "reset" leaves the new optimizer untouched.

Schedule: `continue_schedule(old_wsd, grow_at, total_tokens, rewarm_tokens=...)` returns a `GrownWSD`: the same
Warmup-Stable-Decay plan (wsd.py) with the new total, plus a short re-warm from `rewarm_from` x peak back to the
plateau starting at the growth point. Growth is only allowed from a stable-phase checkpoint, like WSD.extend.

Equal-compute planning: training FLOPs are counted as 6 * params * tokens per phase (`train_flops`), and
`equal_flops_plan` turns one budget into the token counts of the three arms that tools/training/scratch/
growth_experiment.py compares: small for the whole budget, big from random init, and small -> grow -> big.

    grow.py plan --small-params 94e6 --big-params 176e6 --small-tokens 2.7e9 --grow-frac 0.25

The schedule and planning helpers are stdlib only; the operators import torch lazily.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wsd import WSD  # noqa: E402

MODES = ("stack", "interleave", "random")
LLAMA_LAYERS = ("model.layers.",)
LLAMA_RESIDUAL_OUT = ("self_attn.o_proj.weight", "self_attn.o_proj.bias", "mlp.down_proj.weight", "mlp.down_proj.bias")
ENC_RESIDUAL_OUT = ("proj.weight", "proj.bias", "fc2.weight", "fc2.bias")
ENC_SANDWICH_OUT = ("post_ln1.weight", "post_ln2.weight")


# ----------------------------------------------------------------------------- planning (stdlib)
def layer_plan(n_old: int, n_new: int, mode: str = "stack") -> tuple[list[int | None], list[bool]]:
    """(source layer of every layer of the deeper model, or None for a fresh one; whether that layer is ADDED)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not 1 <= n_old < n_new:
        raise ValueError(f"depth growth needs 1 <= old layers < new layers, got {n_old} -> {n_new}")
    if mode == "stack":
        return [i % n_old for i in range(n_new)], [i >= n_old for i in range(n_new)]
    if mode == "random":
        return [i if i < n_old else None for i in range(n_new)], [i >= n_old for i in range(n_new)]
    src = [i * n_old // n_new for i in range(n_new)]
    return src, [i > 0 and src[i] == src[i - 1] for i in range(n_new)]


def train_flops(n_params: float, tokens: float) -> float:
    """Training compute of `tokens` tokens through a model of `n_params` parameters: 6 * N * T
    (2NT forward, 4NT backward). N counts every parameter once; a tied embedding is the output projection."""
    return 6.0 * n_params * tokens


@dataclasses.dataclass(frozen=True)
class FlopsPlan:
    n_small: int
    n_big: int
    budget_flops: float
    grow_frac: float
    small_tokens: int      # arm A: the small model for the whole budget
    big_tokens: int        # arm B: the big model from random init
    grow_at_tokens: int    # arm C: tokens through the small model before growth
    grown_tokens: int      # arm C: tokens through the big model after growth

    @property
    def total_tokens(self) -> int:
        return self.grow_at_tokens + self.grown_tokens

    def flops(self) -> dict[str, float]:
        return {"small": train_flops(self.n_small, self.small_tokens), "big": train_flops(self.n_big, self.big_tokens),
                "grow": train_flops(self.n_small, self.grow_at_tokens) + train_flops(self.n_big, self.grown_tokens)}

    def to_dict(self) -> dict:
        return {**dataclasses.asdict(self), "total_tokens": self.total_tokens, "flops": self.flops()}


def equal_flops_plan(n_small: int, n_big: int, *, small_tokens: float | None = None, budget_flops: float | None = None,
                     grow_frac: float = 0.25, round_to: int = 1) -> FlopsPlan:
    """Token counts of the three arms at one training-FLOPs budget. Give the budget directly or as the tokens the
    small model would see; `grow_frac` is the share of the BUDGET (not of the tokens) spent before growth.
    Counts are rounded down to multiples of `round_to` (tokens per optimizer step), so no arm exceeds the budget."""
    if (small_tokens is None) == (budget_flops is None):
        raise ValueError("give exactly one of small_tokens and budget_flops")
    if not 0 < n_small < n_big:
        raise ValueError("need 0 < n_small < n_big")
    if not 0.0 < grow_frac < 1.0:
        raise ValueError("grow_frac must be in (0, 1)")
    budget = train_flops(n_small, small_tokens) if budget_flops is None else float(budget_flops)

    def whole(tokens: float) -> int:
        return int(tokens + 1e-6) // round_to * round_to

    grow_at = whole(grow_frac * budget / (6.0 * n_small))
    grown = whole((budget - train_flops(n_small, grow_at)) / (6.0 * n_big))
    return FlopsPlan(int(n_small), int(n_big), budget, grow_frac, whole(budget / (6.0 * n_small)),
                     whole(budget / (6.0 * n_big)), grow_at, grown)


# ----------------------------------------------------------------------------- schedule (stdlib)
@dataclasses.dataclass(frozen=True)
class GrownWSD(WSD):
    """A WSD plan with a second, short warmup after growth: lr ramps from `rewarm_from` x plateau back to the
    plateau over `rewarm_tokens` starting at `grow_at`, then stable and decay exactly as WSD. `to_dict()` is a
    superset of WSD's, so resume.py checkpoints and `WSD.from_dict` keep working."""
    grow_at: int = 0
    rewarm_tokens: int = 0
    rewarm_from: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 <= self.rewarm_from <= 1.0:
            raise ValueError("rewarm_from must be in [0, 1]")
        if self.grow_at < 0 or self.rewarm_tokens < 0:
            raise ValueError("grow_at and rewarm_tokens must not be negative")
        if self.grow_at + self.rewarm_tokens > self.decay_start:
            raise ValueError("the re-warm must end before the decay starts")

    def rewarming(self, tokens: float) -> bool:
        return self.grow_at <= tokens < self.grow_at + self.rewarm_tokens

    def phase(self, tokens: int) -> str:
        return "rewarm" if self.rewarming(tokens) else super().phase(tokens)

    def lr_at(self, tokens: float) -> float:
        lr = super().lr_at(tokens)
        if not self.rewarming(tokens):
            return lr
        ramp = (tokens - self.grow_at + 1.0) / (self.rewarm_tokens + 1.0)
        return lr * (self.rewarm_from + (1.0 - self.rewarm_from) * ramp)


def continue_schedule(old: WSD, grow_at: int, total_tokens: int, *, rewarm_tokens: int | None = None,
                      rewarm_from: float = 0.1) -> GrownWSD:
    """The schedule of the grown model: `old`'s plateau, re-warmed at `grow_at`, decaying at the end of
    `total_tokens` (all tokens of the run, before and after growth). `rewarm_tokens` defaults to the original
    warmup length. Raises ValueError unless `grow_at` is in the stable phase of `old`."""
    if old.phase(grow_at) != "stable":
        raise ValueError(f"growth at {grow_at} tokens is in the {old.phase(grow_at)} phase of the old plan; "
                         f"grow from a stable-phase checkpoint ({old.warmup_tokens} <= tokens < {old.decay_start})")
    if total_tokens <= grow_at:
        raise ValueError("total_tokens must exceed grow_at")
    base = {f.name: getattr(old, f.name) for f in dataclasses.fields(WSD)}
    base["total_tokens"] = int(total_tokens)
    return GrownWSD(**base, grow_at=int(grow_at), rewarm_from=rewarm_from,
                    rewarm_tokens=int(old.warmup_tokens if rewarm_tokens is None else rewarm_tokens))


# ----------------------------------------------------------------------------- growth bookkeeping
@dataclasses.dataclass
class GrowthInfo:
    kind: str                           # "depth" | "width"
    family: str                         # "llama" | "obuntu-enc"
    mode: str
    layer_src: list                     # depth: source layer per new layer (None = fresh)
    added: list                         # depth: whether each new layer is an added one
    new_block_scale: float
    param_src: dict                     # new parameter name -> old parameter it was initialised from, or None
    reinit: list                        # parameters whose values were not carried (zeroed, rescaled or fresh)
    params_before: int
    params_after: int
    exact: bool                         # the grown model computes the same function at init (eval mode)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("param_src")
        d["reinit"] = len(self.reinit)
        return d


def n_params(model) -> int:
    """Parameters counted once each (a tied embedding / lm_head pair is one tensor)."""
    return sum(p.numel() for p in model.parameters())


def count_layers(state_dict, prefix: str = LLAMA_LAYERS[0]) -> int:
    """Number of `<prefix><i>.` blocks in a state dict (e.g. a resume.py checkpoint's `model`)."""
    idx = {int(k[len(prefix):].split(".", 1)[0]) for k in state_dict if k.startswith(prefix)}
    return max(idx) + 1 if idx else 0


def _split_layer_key(key: str, prefixes) -> tuple[str, int, str] | None:
    for p in prefixes:
        if key.startswith(p):
            i, _, rest = key[len(p):].partition(".")
            if i.isdigit():
                return p, int(i), rest
    return None


def _grow_depth(old, new, *, prefixes, out_keys, src, added, scale, family, mode, exact) -> GrowthInfo:
    """Fill `new` (already built at the new depth, random init) from `old` following the layer plan."""
    first = next(old.parameters())
    new.to(device=first.device, dtype=first.dtype)
    old_sd, state = old.state_dict(), {}

    def source(key: str):
        """(old key or None for fresh, whether the value is rescaled)."""
        hit = _split_layer_key(key, prefixes)
        if hit is None:
            return key, False
        prefix, i, rest = hit
        scaled = added[i] and scale != 1.0 and rest in out_keys
        return (None if src[i] is None else f"{prefix}{src[i]}.{rest}"), scaled

    for key, fresh in new.state_dict().items():
        old_key, scaled = source(key)
        value = fresh.clone() if old_key is None else old_sd[old_key].clone()
        state[key] = value * scale if scaled else value
    new.load_state_dict(state)
    new.train(old.training)
    param_src, reinit = {}, []
    for name, _ in new.named_parameters():
        old_key, scaled = source(name)
        param_src[name] = old_key
        if old_key is None or scaled:
            reinit.append(name)
    return GrowthInfo("depth", family, mode, list(src), list(added), float(scale), param_src, reinit,
                      n_params(old), n_params(new), exact)


# ----------------------------------------------------------------------------- HF Llama (S2-scratch)
def grow_llama_depth(model, num_layers: int, *, mode: str = "stack", new_block_scale: float = 1.0):
    """A deeper LlamaForCausalLM initialised from `model` (pass the raw module, not a DataParallel/DDP wrapper)."""
    cfg = copy.deepcopy(model.config)
    src, added = layer_plan(cfg.num_hidden_layers, num_layers, mode)
    cfg.num_hidden_layers = num_layers
    new = type(model)(cfg)
    info = _grow_depth(model, new, prefixes=LLAMA_LAYERS, out_keys=LLAMA_RESIDUAL_OUT, src=src, added=added,
                       scale=new_block_scale, family="llama", mode=mode, exact=new_block_scale == 0.0)
    return new, info


def grow_llama_width(model, hidden_size: int, *, intermediate_size: int | None = None):
    """A wider LlamaForCausalLM that computes the same function as `model` (up to float rounding).

    `hidden_size` grows in steps of head_dim x (heads / kv_heads): whole groups of attention heads are appended and
    head_dim stays fixed, so RoPE frequencies of the trained heads do not move. `intermediate_size` defaults to the
    same MLP ratio. New entries of the embedding, o_proj and down_proj (writers into the residual stream) are zero;
    new entries of q/k/v/gate/up (readers) keep the fresh random init."""
    import torch
    cfg = copy.deepcopy(model.config)
    d_old, i_old = cfg.hidden_size, cfg.intermediate_size
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or d_old // heads
    step = head_dim * (heads // kv)
    if heads * head_dim != d_old or heads % kv:
        raise ValueError("width growth needs hidden_size == heads * head_dim and heads divisible by kv_heads")
    if hidden_size < d_old or (hidden_size - d_old) % step:
        raise ValueError(f"hidden_size must be {d_old} + k * {step} (head_dim {head_dim} x {heads // kv} heads per kv head)")
    i_new = i_old * hidden_size // d_old if intermediate_size is None else intermediate_size
    if i_new < i_old or (hidden_size == d_old and i_new == i_old):
        raise ValueError("nothing to grow: need a larger hidden_size or intermediate_size")
    ratio = d_old / hidden_size
    cfg.hidden_size, cfg.intermediate_size, cfg.head_dim = hidden_size, i_new, head_dim
    cfg.num_attention_heads = hidden_size // head_dim
    cfg.num_key_value_heads = cfg.num_attention_heads // (heads // kv)
    cfg.rms_norm_eps = cfg.rms_norm_eps * ratio          # mean over more (zero) dims: keeps eps / mean(x^2) fixed
    new = type(model)(cfg)
    first = next(model.parameters())
    new.to(device=first.device, dtype=first.dtype)
    old_sd, state = model.state_dict(), {}
    writers = ("embed_tokens.weight", "lm_head.weight", "o_proj.weight", "o_proj.bias", "down_proj.weight", "down_proj.bias")
    for key, fresh in new.state_dict().items():
        old = old_sd[key]
        if key.endswith("norm.weight"):                   # RMSNorm gain on the residual stream
            value = torch.full_like(fresh, math.sqrt(ratio))
            value[: old.shape[0]] = old * math.sqrt(ratio)
        else:
            value = torch.zeros_like(fresh) if key.endswith(writers) or fresh.dim() < 2 else fresh.clone()
            value[tuple(slice(0, n) for n in old.shape)] = old
        state[key] = value
    new.load_state_dict(state)
    new.train(model.training)
    names = [n for n, _ in new.named_parameters()]
    info = GrowthInfo("width", "llama", "zero-pad", [], [], 0.0, {n: n for n in names}, [], n_params(model),
                      n_params(new), True)
    return new, info


# ----------------------------------------------------------------------------- obuntu-enc (model.py)
def grow_encoder_depth(model, layers: int, *, mode: str = "stack", new_block_scale: float = 1.0):
    """A deeper obuntu-enc `Encoder` or `MLM` (v1 or v2) initialised from `model`."""
    inner = model.enc if hasattr(model, "enc") else model
    pre = "enc." if inner is not model else ""
    cfg = inner.c
    src, added = layer_plan(cfg.layers, layers, mode)
    new = type(model)(dataclasses.replace(cfg, layers=layers))
    out_keys = ENC_SANDWICH_OUT if cfg.sandwich_norm else ENC_RESIDUAL_OUT
    info = _grow_depth(model, new, prefixes=(pre + "blocks.", pre + "attn_res."), out_keys=out_keys, src=src,
                       added=added, scale=new_block_scale, family="obuntu-enc", mode=mode,
                       exact=new_block_scale == 0.0 and not cfg.attn_res)
    return new, info


# ----------------------------------------------------------------------------- optimizer state
def carry_optimizer_state(old_opt, old_model, new_opt, new_model, info: GrowthInfo, how: str = "copy") -> int:
    """Move Adam-style state across a growth step; returns how many parameters received carried state.

    how="reset": nothing is carried (fresh moments, bias correction restarts).
    how="copy":  a parameter whose value came from an old parameter inherits that parameter's state (moments are
                 copied into the leading corner when the tensor was widened); `info.reinit` parameters stay fresh."""
    if how not in ("copy", "reset"):
        raise ValueError("how must be 'copy' or 'reset'")
    if how == "reset":
        return 0
    import torch
    old_params = dict(old_model.named_parameters())
    skip, carried = set(info.reinit), 0
    for name, p in new_model.named_parameters():
        src = info.param_src.get(name)
        if src is None or name in skip or src not in old_params:
            continue
        saved = old_opt.state.get(old_params[src])
        if not saved:
            continue
        fresh = {}
        for k, v in saved.items():
            if torch.is_tensor(v) and v.dim() > 0 and v.shape == old_params[src].shape:
                buf = torch.zeros_like(p, dtype=v.dtype)
                buf[tuple(slice(0, n) for n in v.shape)] = v
                fresh[k] = buf
            else:
                fresh[k] = v.clone() if torch.is_tensor(v) else copy.deepcopy(v)
        new_opt.state[p] = fresh
        carried += 1
    return carried


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="token counts of the three arms at one training-FLOPs budget")
    p.add_argument("--small-params", type=float, required=True)
    p.add_argument("--big-params", type=float, required=True)
    p.add_argument("--small-tokens", type=float, default=None, help="budget = 6 * small-params * small-tokens")
    p.add_argument("--budget-flops", type=float, default=None)
    p.add_argument("--grow-frac", type=float, default=0.25, help="share of the FLOPs budget spent before growth")
    p.add_argument("--tokens-per-step", type=int, default=1)
    p = sub.add_parser("layers", help="print the layer plan of a depth growth")
    p.add_argument("old", type=int)
    p.add_argument("new", type=int)
    p.add_argument("--mode", choices=MODES, default="stack")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        plan = equal_flops_plan(int(a.small_params), int(a.big_params), small_tokens=a.small_tokens,
                                budget_flops=a.budget_flops, grow_frac=a.grow_frac, round_to=a.tokens_per_step)
        print(json.dumps(plan.to_dict(), indent=1))
    else:
        src, added = layer_plan(a.old, a.new, a.mode)
        print(json.dumps({"source": src, "added": added}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
