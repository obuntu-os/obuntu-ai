#!/usr/bin/env python3
"""Experiment 4: GLM-5.4 loop conversion with a damp gate on the 6-layer Llama proxy.

Converts a pretrained L-layer Llama into a weight-sharing loop transformer:
  - Prelude: layers [0 .. prelude-1] run once
  - Loop:    layers [prelude .. prelude+loop-1] run `cycles` times with shared weights
  - Coda:    layers [prelude+loop .. L-1] run once

On each loop cycle c, the GLM-5.4 damp gate (transformers PR #52355, `modular_glm_loop.py`)
controls how much the cycle modifies the running state:
    beta = sigmoid(Linear(RMSNorm(x0)))        # one scalar per token
    x1   = x0 + beta * (h - x0)
with Linear weight initialised to 0 and bias initialised to `-log(cycles - 1)` so `beta = 0.5`
for 2 cycles at the start of continued training.

Compares three arms at equal continued-training FLOPs (+10% of the pretrain budget) on the same
FineWeb-Edu held-out windows:
  - dense-cont   the pretrained dense model continued for +10% FLOPs
  - loop-gated   prelude 2 / loop 2x2 / coda 2 with GLM-5.4 damp gate, +10% FLOPs
  - loop-nogate  the same loop without the damp gate, +10% FLOPs

Usage:
    python3 tools/training/scratch/loop_experiment.py \
        --manifest ~/obuntu-models/engram-proxy/shards16k/manifest.json \
        --pretrained ~/obuntu-models/engram-proxy/ondevice/dense/seed0/dense \
        --out ~/obuntu-models/loop-proxy \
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grow as G  # noqa: E402
import token_loader as TL  # noqa: E402

ALL_ARMS = ("dense-cont", "loop-gated", "loop-nogate", "loop-dory")


def loop_effective_layers(total_layers: int, prelude: int, loop: int, cycles: int) -> int:
    if prelude < 0 or loop <= 0 or cycles < 1 or prelude + loop > total_layers:
        raise ValueError(f"Invalid loop split prelude={prelude}, loop={loop}, cycles={cycles} for L={total_layers}")
    coda = total_layers - prelude - loop
    return prelude + cycles * loop + coda


def damp_gate_init_bias(cycles: int) -> float:
    return -math.log(max(1, cycles - 1)) if cycles > 1 else 0.0


def sample_dory_depth(rng: random.Random, max_k: int = 2, one_loop_prob: float = 0.10) -> int:
    """Dory 2.0 mixed-depth sampling: 10% forced k=1 override, else uniform in {1..max_k}."""
    if max_k <= 1 or rng.random() < one_loop_prob:
        return 1
    return rng.randint(1, max_k)


def _build_torch_classes():
    import torch
    import torch.nn as nn

    class DampGate(nn.Module):
        """GLM-5.4 per-cycle scalar damp gate: `x0 + sigmoid(Linear(RMSNorm(x0))) * (h - x0)`."""

        def __init__(self, hidden_size: int, cycles: int = 2, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.norm_weight = nn.Parameter(torch.ones(hidden_size))
            self.proj = nn.Linear(hidden_size, 1, bias=True)
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, damp_gate_init_bias(cycles))
            self.last_mean_beta: float = 0.5

        def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (y * self.norm_weight.float()).to(x.dtype)

        def forward(self, x0: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
            beta = torch.sigmoid(self.proj(self._rms_norm(x0)))
            self.last_mean_beta = float(beta.detach().float().mean())
            return x0 + beta * (h - x0)

    class LoopedLlama(nn.Module):
        """Wraps an HF `LlamaForCausalLM` to execute layers `[prelude : prelude + loop]` `cycles` times."""

        def __init__(
            self,
            lm,
            *,
            prelude: int = 2,
            loop: int = 2,
            cycles: int = 2,
            gated: bool = True,
        ):
            super().__init__()
            n_layers = len(lm.model.layers)
            self._eff_layers = loop_effective_layers(n_layers, prelude, loop, cycles)
            self.lm = lm
            self.prelude = prelude
            self.loop = loop
            self.cycles = cycles
            self.gated = gated
            eps = float(getattr(lm.config, "rms_norm_eps", 1e-5))
            d = int(lm.config.hidden_size)
            self.gates = nn.ModuleList([DampGate(d, cycles=cycles, eps=eps) for _ in range(cycles)]) if gated else None

        @property
        def effective_layers(self) -> int:
            return self._eff_layers

        def flop_params(self) -> int:
            """Effective per-token parameter count for 6 * N_eff * T FLOP accounting."""
            layer_params = sum(p.numel() for p in self.lm.model.layers[0].parameters())
            total_lm = G.n_params(self.lm)
            extra_layer_passes = (self.cycles - 1) * self.loop * layer_params
            gate_params = sum(p.numel() for p in self.gates.parameters()) if self.gates is not None else 0
            return total_lm + extra_layer_passes + gate_params

        def physical_params(self) -> int:
            gate_params = sum(p.numel() for p in self.gates.parameters()) if self.gates is not None else 0
            return G.n_params(self.lm) + gate_params

        def gate_means(self) -> list[float]:
            if self.gates is None:
                return []
            return [round(g.last_mean_beta, 4) for g in self.gates]

        def _run_layer(self, layer, hidden_states, causal_mask, position_ids, position_embeddings):
            out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
            return out[0] if isinstance(out, tuple) else out

        def forward(self, input_ids: torch.Tensor):
            m = self.lm.model
            bsz, seqlen = input_ids.shape
            device = input_ids.device
            x = m.embed_tokens(input_ids)
            position_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
            position_embeddings = m.rotary_emb(x, position_ids)

            mask = torch.full((seqlen, seqlen), float("-inf"), device=device, dtype=x.dtype)
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)

            layers = m.layers
            for i in range(self.prelude):
                x = self._run_layer(layers[i], x, mask, position_ids, position_embeddings)

            for c in range(self.cycles):
                x0 = x
                h = x0
                for i in range(self.prelude, self.prelude + self.loop):
                    h = self._run_layer(layers[i], h, mask, position_ids, position_embeddings)
                x = self.gates[c](x0, h) if self.gates is not None else h

            for i in range(self.prelude + self.loop, len(layers)):
                x = self._run_layer(layers[i], x, mask, position_ids, position_embeddings)

            x = m.norm(x)
            return self.lm.lm_head(x)

    class LoopConditioner(nn.Module):
        """Dory 2.0 zero-init sinusoidal MLP conditioning on progress tau=i/k and budget kappa=k/K."""

        def __init__(self, hidden_size: int, n_freqs: int = 8):
            super().__init__()
            self.register_buffer("freqs", torch.tensor([2.0 ** f * math.pi for f in range(n_freqs)], dtype=torch.float32))
            in_dim = 4 * n_freqs
            self.fc1 = nn.Linear(in_dim, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)
            # Zero-init output projection so retrofitting a 1-loop checkpoint is bit-for-bit identical at step 0
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def _fourier(self, val: float, device: torch.device) -> torch.Tensor:
            ang = self.freqs.to(device) * float(val)
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

        def forward(self, tau: float, kappa: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            feat = torch.cat([self._fourier(tau, device), self._fourier(kappa, device)], dim=-1)
            h = torch.nn.functional.silu(self.fc1(feat))
            return self.fc2(h).to(dtype)

    class AdaptiveDeltaGate(nn.Module):
        """Dory 2.0 adaptive per-token/channel gate: s_i = s_{i-1} + beta_i * (r_i - s_{i-1})."""

        def __init__(self, hidden_size: int, max_k: int = 2, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.norm_w = nn.Parameter(torch.ones(hidden_size))
            self.state_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.cond_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.state_proj.weight)
            nn.init.constant_(self.state_proj.bias, damp_gate_init_bias(max_k))
            nn.init.zeros_(self.cond_proj.weight)
            self.last_mean_beta: float = 0.5

        def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (y * self.norm_w.float()).to(x.dtype)

        def forward(self, s_prev: torch.Tensor, s_in: torch.Tensor, r_cur: torch.Tensor, c_i: torch.Tensor) -> torch.Tensor:
            beta = torch.sigmoid(self.state_proj(self._rms_norm(s_in)) + self.cond_proj(c_i))
            self.last_mean_beta = float(beta.detach().float().mean())
            return s_prev + beta * (r_cur - s_prev)

    class DoryLoopedLlama(nn.Module):
        """Nemotron Dory 2.0 loop wrapper: unconditioned prelude, input re-injection, adaptive-delta gate,
        zero-init (tau, kappa) conditioning, variable depth k in {1..max_k} (bit-for-bit identical at k=1 init)."""

        def __init__(self, lm, *, prelude: int = 2, loop: int = 2, max_k: int = 2):
            super().__init__()
            n_layers = len(lm.model.layers)
            self._eff_layers = loop_effective_layers(n_layers, prelude, loop, max_k)
            self.lm = lm
            self.prelude = prelude
            self.loop = loop
            self.max_k = max_k
            eps = float(getattr(lm.config, "rms_norm_eps", 1e-5))
            d = int(lm.config.hidden_size)
            self.loop_cond = LoopConditioner(d)
            self.coda_cond = LoopConditioner(d)
            self.delta_gate = AdaptiveDeltaGate(d, max_k=max_k, eps=eps)
            # Zero-init input re-injection blend weight for cycles i >= 2 so pass 2 starts smoothly
            self.inj_scale = nn.Parameter(torch.tensor(0.5))

        @property
        def effective_layers(self) -> int:
            return self._eff_layers

        def physical_params(self) -> int:
            extra = (
                sum(p.numel() for p in self.loop_cond.parameters())
                + sum(p.numel() for p in self.coda_cond.parameters())
                + sum(p.numel() for p in self.delta_gate.parameters())
                + 1
            )
            return G.n_params(self.lm) + extra

        def flop_params(self, k: int | None = None) -> int:
            kk = self.max_k if k is None else int(k)
            layer_params = sum(p.numel() for p in self.lm.model.layers[0].parameters())
            return self.physical_params() + (kk - 1) * self.loop * layer_params

        def gate_means(self) -> list[float]:
            return [round(self.delta_gate.last_mean_beta, 4)]

        def _run_layer(self, layer, hidden_states, causal_mask, position_ids, position_embeddings):
            out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
            return out[0] if isinstance(out, tuple) else out

        def forward(self, input_ids: torch.Tensor, k: int | None = None):
            kk = self.max_k if k is None else int(k)
            if kk < 1 or kk > self.max_k:
                raise ValueError(f"k={kk} outside [1, {self.max_k}]")
            m = self.lm.model
            bsz, seqlen = input_ids.shape
            device = input_ids.device
            x = m.embed_tokens(input_ids)
            position_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
            position_embeddings = m.rotary_emb(x, position_ids)
            mask = torch.full((seqlen, seqlen), float("-inf"), device=device, dtype=x.dtype)
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)

            layers = m.layers
            # Unconditioned input block (shared KV across all loop counts k)
            for i in range(self.prelude):
                x = self._run_layer(layers[i], x, mask, position_ids, position_embeddings)
            h_in = x
            kappa = kk / float(self.max_k)

            # Cycle 1: zero-init conditioning => exact identity with unlooped base model at k=1 init
            c1 = self.loop_cond(1.0 / kk, kappa, device, x.dtype)
            r = h_in + c1
            for i in range(self.prelude, self.prelude + self.loop):
                r = self._run_layer(layers[i], r, mask, position_ids, position_embeddings)
            s = r

            # Cycles 2..k: input re-injection + conditioned recurrent core + adaptive-delta update
            for step_i in range(2, kk + 1):
                c_i = self.loop_cond(step_i / float(kk), kappa, device, x.dtype)
                s_in = s + self.inj_scale.to(x.dtype) * h_in
                r = s_in + c_i
                for i in range(self.prelude, self.prelude + self.loop):
                    r = self._run_layer(layers[i], r, mask, position_ids, position_embeddings)
                s = self.delta_gate(s, s_in, r, c_i)

            # Conditioned coda block (zero-init at step 0)
            c_out = self.coda_cond(1.0, kappa, device, x.dtype)
            x = s + c_out
            for i in range(self.prelude + self.loop, len(layers)):
                x = self._run_layer(layers[i], x, mask, position_ids, position_embeddings)

            x = m.norm(x)
            return self.lm.lm_head(x)

    def depth_distill_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        temp: float = 1.0,
    ) -> torch.Tensor:
        """Zero-VRAM self-teaching Depth Distillation: forward KL from deeper loop k' to shallower k."""
        t = max(1e-4, float(temp))
        log_p = torch.nn.functional.log_softmax(student_logits.float() / t, dim=-1)
        q = torch.nn.functional.softmax(teacher_logits.detach().float() / t, dim=-1)
        kl = torch.nn.functional.kl_div(log_p, q, reduction="batchmean") * (t * t)
        n_tok = max(1, int(student_logits.shape[0] * student_logits.shape[1]))
        return kl * (student_logits.shape[0] / n_tok)

    return DampGate, LoopedLlama, LoopConditioner, AdaptiveDeltaGate, DoryLoopedLlama, depth_distill_loss


def __getattr__(name: str):
    names = ("DampGate", "LoopedLlama", "LoopConditioner", "AdaptiveDeltaGate", "DoryLoopedLlama", "depth_distill_loss")
    if name in names:
        objs = _build_torch_classes()
        for k, v in zip(names, objs):
            globals()[k] = v
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_pretrained_llama(path: pathlib.Path):
    from transformers import LlamaForCausalLM

    hf_dir = path / "hf-pretrained" if (path / "hf-pretrained").is_dir() else path
    return LlamaForCausalLM.from_pretrained(hf_dir)


def run_arm(
    arm: str,
    *,
    seed: int,
    pretrained_dir: pathlib.Path,
    manifest: pathlib.Path,
    val_batches: list[Any],
    vocab: int,
    base_tokens: float,
    extra_flops_frac: float,
    prelude: int,
    loop: int,
    cycles: int,
    bs: int,
    seq_len: int,
    peak_lr: float,
    device: str,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    LoopedLlamaCls = __getattr__("LoopedLlama")
    DoryLoopedCls = __getattr__("DoryLoopedLlama")
    dd_loss_fn = __getattr__("depth_distill_loss")
    cuda = torch.cuda.is_available() and device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    torch.manual_seed(seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    lm = load_pretrained_llama(pretrained_dir)
    n_dense = G.n_params(lm)
    budget_flops = G.train_flops(n_dense, base_tokens * extra_flops_frac)

    if arm == "dense-cont":
        model: nn.Module = lm.to(dev)
        flop_params = n_dense
        phys_params = n_dense
        eff_layers = len(lm.model.layers)
    elif arm == "loop-gated":
        model = LoopedLlamaCls(lm, prelude=prelude, loop=loop, cycles=cycles, gated=True).to(dev)
        flop_params = model.flop_params()
        phys_params = model.physical_params()
        eff_layers = model.effective_layers
    elif arm == "loop-nogate":
        model = LoopedLlamaCls(lm, prelude=prelude, loop=loop, cycles=cycles, gated=False).to(dev)
        flop_params = model.flop_params()
        phys_params = model.physical_params()
        eff_layers = model.effective_layers
    elif arm == "loop-dory":
        model = DoryLoopedCls(lm, prelude=prelude, loop=loop, max_k=cycles).to(dev)
        # Mixed-depth average FLOPs per step (10% k=1 + 90% uniform 1..cycles)
        avg_k = 0.10 * 1.0 + 0.90 * (0.5 * (1 + cycles))
        layer_params = sum(p.numel() for p in model.lm.model.layers[0].parameters())
        flop_params = int(round(model.physical_params() + (avg_k - 1.0) * loop * layer_params))
        phys_params = model.physical_params()
        eff_layers = model.effective_layers
    else:
        raise ValueError(f"Unknown arm: {arm}")

    per_step = bs * seq_len
    total_tokens = max(per_step, int(round(budget_flops / (6.0 * flop_params) / per_step)) * per_step)
    total_steps = total_tokens // per_step
    warmup_steps = max(1, int(round(total_steps * 0.1)))

    val = [b.to(dev) for b in val_batches]

    def eval_val(k_override: int | None = None) -> float:
        was = model.training
        model.eval()
        tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for x in val:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    out = model(x[:, :-1], k=k_override) if isinstance(model, DoryLoopedCls) else model(x[:, :-1])
                    lg = out.logits if hasattr(out, "logits") else out
                tot += F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        model.train(was)
        return float(tot) / max(1, len(val))

    val_before = eval_val()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=peak_lr, betas=(0.9, 0.95),
    )

    loader = TL.TokenLoader(manifest, seq_len, bs, seed=seed + 500, holdout_last=1)
    dory_rng = random.Random(seed + 1234)
    curve = [{"step": 0, "tokens": 0, "val_loss": round(val_before, 5)}]
    eval_points = {max(1, int(round(total_steps * f))) for f in (0.25, 0.5, 0.75, 1.0)}
    t0 = time.monotonic()
    model.train()
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            cur_lr = peak_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur_lr = peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x = torch.from_numpy(loader.next_batch()).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
            if isinstance(model, DoryLoopedCls):
                k_step = sample_dory_depth(dory_rng, max_k=cycles, one_loop_prob=0.10)
                lg = model(x[:, :-1], k=k_step)
                loss = F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
                # Zero-VRAM self-teaching depth distillation: in second half of training, k=max_k teaches k < max_k
                if k_step < cycles and step > total_steps // 2:
                    with torch.no_grad():
                        lg_t = model(x[:, :-1], k=cycles)
                    loss = loss + 0.2 * dd_loss_fn(lg, lg_t)
            else:
                out = model(x[:, :-1])
                lg = out.logits if hasattr(out, "logits") else out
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
            vl = eval_val()
            rec: dict[str, Any] = {"step": step, "tokens": step * per_step, "val_loss": round(vl, 5)}
            if isinstance(model, DoryLoopedCls):
                rec["val_loss_k1"] = round(eval_val(k_override=1), 5)
                rec["gate_beta"] = model.gate_means()
            elif isinstance(model, LoopedLlamaCls) and model.gated:
                rec["gate_beta"] = model.gate_means()
            curve.append(rec)

    if cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.monotonic() - t0
    val_after = curve[-1]["val_loss"]
    out_res: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "physical_params": phys_params,
        "flop_params": flop_params,
        "effective_layers": eff_layers,
        "steps": total_steps,
        "tokens": total_tokens,
        "flops": G.train_flops(flop_params, total_tokens),
        "val_loss_before": round(val_before, 5),
        "val_loss_after": round(val_after, 5),
        "delta_from_init": round(val_after - val_before, 5),
        "gate_beta": model.gate_means() if isinstance(model, (LoopedLlamaCls, DoryLoopedCls)) else [],
        "seconds": round(elapsed, 2),
        "tokens_per_s": round(total_tokens / max(1e-6, elapsed)),
        "peak_gpu_mb": int(torch.cuda.max_memory_allocated(dev) / 2**20) if cuda else 0,
        "curve": curve,
    }
    if isinstance(model, DoryLoopedCls):
        out_res["val_loss_k1"] = curve[-1].get("val_loss_k1")
    return out_res


def format_report(results: list[dict[str, Any]]) -> str:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)

    dense_by_seed = {r["seed"]: r["val_loss_after"] for r in by_arm.get("dense-cont", [])}
    lines = [
        "# Experiment 4: GLM-5.4 loop conversion with damp gate (+10% equal FLOPs)",
        "",
        "| arm | phys params | eff layers | tokens | val before | val after | vs dense-cont | gate beta | tok/s | sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        rs = by_arm.get(arm)
        if not rs:
            continue
        mean_before = sum(x["val_loss_before"] for x in rs) / len(rs)
        mean_after = sum(x["val_loss_after"] for x in rs) / len(rs)
        diffs = [x["val_loss_after"] - dense_by_seed[x["seed"]] for x in rs if x["seed"] in dense_by_seed]
        vs = "-" if arm == "dense-cont" or not diffs else f"{sum(diffs)/len(diffs):+.4f}"
        beta_s = str(rs[-1]["gate_beta"]) if rs[-1].get("gate_beta") else "-"
        lines.append(
            f"| {arm} | {rs[0]['physical_params']:,} | {rs[0]['effective_layers']} | {rs[0]['tokens']:,} | "
            f"{mean_before:.4f} | {mean_after:.4f} | {vs} | {beta_s} | "
            f"{sum(x['tokens_per_s'] for x in rs)/len(rs):.0f} | {sum(x['seconds'] for x in rs)/len(rs):.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--pretrained", type=pathlib.Path, required=True, help="Pretrained dense Llama dir")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--base-tokens", type=float, default=44e6, help="Pretraining tokens for the extra-FLOPs budget")
    ap.add_argument("--extra-flops-frac", type=float, default=0.10, help="Continued training FLOP share (GLM-5.4: 0.10)")
    ap.add_argument("--prelude", type=int, default=2)
    ap.add_argument("--loop", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--peak-lr", type=float, default=3e-4)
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
                val_batches=val_batches, vocab=vocab, base_tokens=a.base_tokens,
                extra_flops_frac=a.extra_flops_frac, prelude=a.prelude, loop=a.loop,
                cycles=a.cycles, bs=a.bs, seq_len=a.seq_len, peak_lr=a.peak_lr, device=a.device,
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
