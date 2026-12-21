#!/usr/bin/env python3
"""Warmup-Stable-Decay (WSD) learning-rate schedule, defined in TOKENS.

WSD (MiniCPM, arXiv 2404.06395; Hagele et al., arXiv 2405.18392) keeps the learning rate flat after warmup and
only decays over the last `decay_frac` of the planned run. A cosine schedule bakes the total length into every
step; WSD does not, so a run can be EXTENDED: resume from a checkpoint taken in the stable phase, give the new
(larger) planned total, and the learning rate simply carries on at the plateau.

    s = WSD(peak_lr=6e-4, total_tokens=2_700_000_000, warmup_tokens=27_000_000, decay_frac=0.1)
    lr = s.lr_at(tokens_seen)                 # warmup -> peak -> decay to peak * min_lr_frac
    s2 = s.extend(5_000_000_000)              # same plateau, decay now starts at 4.5B tokens
    s.problems_resuming(s2, tokens_seen)      # [] if a checkpoint at tokens_seen can continue under s2

Decay shapes over the final `decay_frac` (t = progress through the decay, 0 -> 1):
  linear : lr = peak * (1 - (1 - min_lr_frac) * t)
  sqrt   : lr = peak * (1 - (1 - min_lr_frac) * sqrt(t))      ("1-sqrt", best in 2405.18392)
Stdlib only.
"""
from __future__ import annotations

import dataclasses
import math

DECAYS = ("linear", "sqrt")


@dataclasses.dataclass(frozen=True)
class WSD:
    peak_lr: float
    total_tokens: int
    warmup_tokens: int = 0
    decay_frac: float = 0.1
    decay: str = "sqrt"
    min_lr_frac: float = 0.0
    decay_tokens: int | None = None   # absolute decay length; overrides decay_frac when set

    def __post_init__(self):
        if self.decay not in DECAYS:
            raise ValueError(f"decay must be one of {DECAYS}, got {self.decay!r}")
        if self.total_tokens <= 0 or self.peak_lr <= 0:
            raise ValueError("total_tokens and peak_lr must be positive")
        if not 0.0 <= self.decay_frac <= 1.0 or not 0.0 <= self.min_lr_frac <= 1.0:
            raise ValueError("decay_frac and min_lr_frac must be in [0, 1]")
        if self.warmup_tokens < 0 or self.warmup_tokens > self.decay_start:
            raise ValueError("warmup must end before the decay starts")

    @property
    def decay_len(self) -> int:
        n = self.decay_tokens if self.decay_tokens is not None else int(round(self.total_tokens * self.decay_frac))
        return max(0, min(int(n), self.total_tokens))

    @property
    def decay_start(self) -> int:
        return self.total_tokens - self.decay_len

    def phase(self, tokens: int) -> str:
        if tokens < self.warmup_tokens:
            return "warmup"
        return "stable" if tokens < self.decay_start else "decay"

    def lr_at(self, tokens: float) -> float:
        if tokens < self.warmup_tokens:
            return self.peak_lr * (tokens + 1.0) / (self.warmup_tokens + 1.0)   # nonzero at token 0
        if tokens < self.decay_start:
            return self.peak_lr
        n = self.decay_len
        t = 1.0 if n == 0 else min(1.0, (tokens - self.decay_start) / n)
        shape = t if self.decay == "linear" else math.sqrt(t)
        return self.peak_lr * (1.0 - (1.0 - self.min_lr_frac) * shape)

    def extend(self, new_total_tokens: int, **overrides) -> "WSD":
        """Same peak/warmup/shape, new planned total (decay moves to the new end)."""
        if new_total_tokens <= 0:
            raise ValueError("new_total_tokens must be positive")
        return dataclasses.replace(self, total_tokens=int(new_total_tokens), **overrides)

    def problems_resuming(self, new: "WSD", tokens_seen: int) -> list[str]:
        """Why a checkpoint saved at `tokens_seen` under `self` cannot continue under `new` (empty = fine)."""
        out = []
        for f in ("peak_lr", "warmup_tokens", "decay", "min_lr_frac"):
            if getattr(self, f) != getattr(new, f):
                out.append(f"{f} changed: {getattr(self, f)} -> {getattr(new, f)}")
        if new == self:
            return out
        if tokens_seen > self.decay_start:
            out.append(f"checkpoint at {tokens_seen} tokens is already in the decay phase of the old plan "
                       f"(starts at {self.decay_start}); only a stable-phase checkpoint can be extended")
        if tokens_seen > new.decay_start:
            out.append(f"{tokens_seen} tokens is past the new decay start {new.decay_start}")
        return out

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WSD":
        return cls(**{k: d[k] for k in (f.name for f in dataclasses.fields(cls)) if k in d})
