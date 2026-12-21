#!/usr/bin/env python3
"""Session-aware checkpointing for runs chained across 12-hour Kaggle sessions.

    clock = SessionClock()                      # budget from env OBUNTU_SESSION_BUDGET_MIN (unset = unlimited)
    ck = Checkpointer(out_dir, every_min=20)    # ckpt.pt, previous one kept as ckpt.prev.pt
    state = ck.load()                           # None on the first session
    ...
    if ck.due() or clock.should_stop():         # every N minutes, and once more before the budget runs out
        ck.save(make_state(model, opt, scaler, sched, loader, tokens_seen, step))
    if clock.should_stop():
        break                                   # the next session resumes from ckpt.pt

Saves are atomic (write temp file, fsync, rename), so a kill mid-save leaves the previous checkpoint intact.
The state holds model/optimizer/GradScaler state, the WSD schedule description, the data-loader RNG state
and tokens_seen, which is what an extended run (WSD.extend) needs. torch is imported only when saving with
the default saver, so the helpers are testable without it.
"""
from __future__ import annotations

import os
import pathlib
import time

BUDGET_ENV = "OBUNTU_SESSION_BUDGET_MIN"
RESERVE_ENV = "OBUNTU_SESSION_RESERVE_MIN"


def _env_float(name: str, default: float | None) -> float | None:
    v = os.environ.get(name, "").strip()
    return float(v) if v else default


class SessionClock:
    """Minutes since construction against OBUNTU_SESSION_BUDGET_MIN; `should_stop` leaves a reserve to save and export."""

    def __init__(self, budget_min: float | None = None, reserve_min: float | None = None, time_fn=time.monotonic):
        self.budget_min = budget_min if budget_min is not None else _env_float(BUDGET_ENV, None)
        self.reserve_min = reserve_min if reserve_min is not None else _env_float(RESERVE_ENV, 10.0)
        self._t, self._t0 = time_fn, time_fn()

    def elapsed_min(self) -> float:
        return (self._t() - self._t0) / 60.0

    def remaining_min(self) -> float:
        return float("inf") if self.budget_min is None else self.budget_min - self.elapsed_min()

    def should_stop(self) -> bool:
        return self.budget_min is not None and self.remaining_min() <= self.reserve_min


class Checkpointer:
    def __init__(self, directory, every_min: float = 20.0, name: str = "ckpt", save_fn=None, load_fn=None,
                 time_fn=time.monotonic):
        self.dir = pathlib.Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every_min, self._t = every_min, time_fn
        self.path, self.prev = self.dir / f"{name}.pt", self.dir / f"{name}.prev.pt"
        self._save, self._load = save_fn, load_fn
        self._last = time_fn()

    def due(self) -> bool:
        return (self._t() - self._last) / 60.0 >= self.every_min

    def save(self, state: dict) -> pathlib.Path:
        save = self._save
        if save is None:
            import torch
            save = torch.save
        tmp = self.path.with_name(self.path.name + f".tmp{os.getpid()}")
        with tmp.open("wb") as f:
            save(state, f)
            f.flush()
            os.fsync(f.fileno())
        if self.path.exists():
            os.replace(self.path, self.prev)
        os.replace(tmp, self.path)
        self._last = self._t()
        return self.path

    def load(self) -> dict | None:
        """Newest readable checkpoint (ckpt.pt, else ckpt.prev.pt), or None."""
        load = self._load
        if load is None:
            import torch
            load = lambda f: torch.load(f, map_location="cpu", weights_only=False)  # noqa: E731
        for p in (self.path, self.prev):
            if p.exists():
                try:
                    with p.open("rb") as f:
                        return load(f)
                except Exception as e:  # noqa: BLE001  a truncated file falls back to the previous checkpoint
                    print(f"checkpoint {p} unreadable ({e}); trying the previous one", flush=True)
        return None


def _raw(model):
    return model.module if hasattr(model, "module") else model


def make_state(model, opt, scaler, sched, loader, tokens_seen: int, step: int, extra: dict | None = None) -> dict:
    """Everything needed to continue: weights, optimizer, scaler, schedule, loader RNG, counters.
    `loader` is a loader, or, under DDP, the list of every rank's loader.state_dict() (each rank resumes its own)."""
    return {"model": _raw(model).state_dict(), "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
            "sched": sched.to_dict(),
            "loader": loader if isinstance(loader, list) else loader.state_dict(),   # a list = one state per rank
            "tokens_seen": int(tokens_seen), "step": int(step), "extra": extra or {}}


def apply_state(state: dict, model, opt, scaler, loader) -> tuple[int, int]:
    """Restore into live objects; returns (tokens_seen, step). The caller builds the (possibly extended) schedule
    and checks it with `WSD.from_dict(state["sched"]).problems_resuming(new_sched, tokens_seen)`."""
    _raw(model).load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    if scaler is not None and scaler.is_enabled() and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    ls = state["loader"]
    loader.load_state_dict(ls[loader.rank] if isinstance(ls, list) else ls)
    return int(state["tokens_seen"]), int(state["step"])
