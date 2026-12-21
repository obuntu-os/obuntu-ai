"""Tiny GPU-side running mean that never forces a host-device sync until you ask for the value.

``float(loss)`` / ``loss.item()`` blocks the host until every queued kernel has finished, so calling
it once per (micro-)step serialises CPU launch work with GPU compute. ``RunningMean`` keeps the sum on
the tensor's own device (a single in-place add per update, no sync) and a plain Python count; only
``compute()`` reads the value back. Call ``update`` every step and ``compute`` at log steps.
"""
from __future__ import annotations

try:
    import torch
except ImportError:  # keep the module importable (and the CPU test skippable) without torch
    torch = None  # type: ignore[assignment]


class RunningMean:
    """sum(value * weight) / sum(weight) accumulated without host syncs.

    ``value`` may be a 0-d tensor (stays on its device, detached) or a Python number.
    ``weight`` must be a Python number (e.g. a token count known on the CPU).
    """

    def __init__(self) -> None:
        self._sum = None   # lazily created on the device of the first tensor value
        self._py = 0.0     # Python-number contributions (no device involved)
        self.weight = 0.0

    def update(self, value, weight: float = 1.0) -> None:
        if torch is not None and isinstance(value, torch.Tensor):
            # float64 on the device (one scalar add per update, so the cost is nil) keeps the sum as exact as
            # the Python-float accumulation it replaces; MPS has no float64.
            v = value.detach().to(torch.float32 if value.device.type == "mps" else torch.float64)
            if weight != 1.0:
                v = v * weight
            if self._sum is None:
                self._sum = v.reshape(()).clone()
            else:
                self._sum += v.reshape(()).to(self._sum.device)
        else:
            self._py += float(value) * weight
        self.weight += weight

    def compute(self) -> float:
        """The weighted mean (0.0 when empty). This is the only call that syncs."""
        if self.weight <= 0:
            return 0.0
        total = self._py + (float(self._sum) if self._sum is not None else 0.0)
        return total / self.weight

    def reset(self) -> None:
        self._sum = None
        self._py = 0.0
        self.weight = 0.0

    def pop(self) -> float:
        """compute() then reset(): the usual 'read at a log step' pattern."""
        m = self.compute()
        self.reset()
        return m


def prefetch(fn, items, depth: int = 1):
    """Yield ``fn(item)`` for each item, computing up to ``depth`` results ahead on a background thread.

    Use it to overlap CPU work (image decode, tokenising, processor calls) with the GPU step that is
    running on the main thread. ``fn`` must not touch CUDA state the main thread is using; return CPU
    (ideally pinned) tensors and do the ``.to(device, non_blocking=True)`` on the main thread. Exceptions in
    ``fn`` are re-raised when that item is reached. Order is preserved.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    it = iter(items)
    with ThreadPoolExecutor(max_workers=1) as ex:
        q: deque = deque()

        def fill() -> None:
            while len(q) < depth:
                try:
                    q.append(ex.submit(fn, next(it)))
                except StopIteration:
                    return

        fill()
        while q:
            out = q.popleft().result()
            fill()
            yield out


def fused_adamw_kwargs(params) -> dict:
    """``{"fused": True}`` when every parameter is a floating-point CUDA tensor, else ``{}``.

    ``params`` is whatever you would pass to ``torch.optim.AdamW`` (tensors or param-group dicts).
    Fused AdamW is one multi-tensor kernel and, under a GradScaler, skips the ``found_inf.item()`` sync.
    """
    if torch is None:
        return {}
    flat = []
    for p in params:
        flat.extend(p["params"] if isinstance(p, dict) else [p])
    ok = bool(flat) and all(isinstance(p, torch.Tensor) and p.is_cuda and p.is_floating_point() for p in flat)
    return {"fused": True} if ok else {}
