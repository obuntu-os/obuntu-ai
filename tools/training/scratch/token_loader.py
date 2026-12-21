#!/usr/bin/env python3
"""Random-window reader over the uint16 shards written by shard_corpus.py.

    L = TokenLoader("shards/manifest.json", seq_len=512, batch_size=16, rank=r, world_size=w, seed=0)
    x = L.next_batch()            # int64 numpy [batch, seq_len + 1]; inputs x[:, :-1], targets x[:, 1:]
    state = L.state_dict()        # JSON/pickle friendly; load_state_dict() resumes the exact same stream

Sampling. Each source (a family of shards) is cut into fixed slots of seq_len tokens (+1 for the shifted target).
Per source and epoch a seeded permutation of all slots is built, and rank r takes entries r, r+W, r+2W, ...,
so ranks read DISJOINT windows, every window is seen once per epoch (no replacement), and all ranks stay in
lock-step. Each epoch also shifts the slot grid by a seeded offset so repeated epochs see different windows.
Rows of a batch choose their source by --weights (default: proportional to tokens, i.e. the corpus mix); a small
source such as ToolACE simply cycles through more epochs than FineWeb-Edu.
The whole stream is a function of (manifest, seed, rank, world_size, seq_len, weights) and the saved state
(one RNG state plus an (epoch, position) pair per source), so a restored loader continues bit-for-bit.

`holdout_last=N` keeps the last N shards of every source that has more than N out of "train" and serves them
as split="val" (held-out loss without touching the training stream).
`PrefetchLoader` wraps a loader with a background thread, torch tensors and optional pinned memory;
its state_dict() describes the batches already *consumed*, not the ones still sitting in the queue.
numpy only (torch is imported lazily by PrefetchLoader).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import queue
import threading

import numpy as np


def _stable_int(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little")


class _Source:
    def __init__(self, name: str, shards: list[dict], root: pathlib.Path):
        self.name = name
        self.files = [root / s["file"] for s in shards]
        self.lens = np.array([s["tokens"] for s in shards], dtype=np.int64)
        self.tokens = int(self.lens.sum())
        self._mm: dict[int, np.ndarray] = {}
        self._plan_key = None
        self._plan = None

    def shard(self, i: int) -> np.ndarray:
        if i not in self._mm:
            self._mm[i] = np.memmap(self.files[i], dtype="<u2", mode="r")
        return self._mm[i]

    def plan(self, seed: int, epoch: int, seq: int, rank: int, world: int):
        """(grid offset, cumulative slots per shard, this rank's slot ids in visiting order) for one epoch."""
        key = (seed, epoch, seq, rank, world)
        if self._plan_key != key:
            rng = np.random.default_rng(np.random.SeedSequence([seed, _stable_int(self.name), epoch]))
            off = int(rng.integers(0, seq))
            n = np.maximum((self.lens - off - 1) // seq, 0)
            cum = np.concatenate([[0], np.cumsum(n)])
            total = int(cum[-1])
            if total < world:
                raise ValueError(f"source {self.name!r} has {total} windows, fewer than world_size={world}")
            perm = rng.permutation(total)
            self._plan = (off, cum, perm[rank::world][: total // world])
            self._plan_key = key
        return self._plan


class TokenLoader:
    def __init__(self, manifest, seq_len: int, batch_size: int, *, rank: int = 0, world_size: int = 1,
                 seed: int = 0, weights: dict[str, float] | None = None, split: str = "train",
                 holdout_last: int = 0, sources: list[str] | None = None):
        if not 0 <= rank < world_size:
            raise ValueError("need 0 <= rank < world_size")
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        mp = pathlib.Path(manifest)
        self.manifest = json.loads(mp.read_text())
        self.root = mp.parent
        self.seq_len, self.batch_size = seq_len, batch_size
        self.rank, self.world_size, self.seed, self.split = rank, world_size, seed, split
        by: dict[str, list[dict]] = {}
        for s in sorted(self.manifest["shards"], key=lambda s: (s["source"], s["index"])):
            by.setdefault(s["source"], []).append(s)
        chosen = {}
        for name, sh in by.items():
            if sources is not None and name not in sources:
                continue
            if holdout_last and len(sh) > holdout_last:
                part = sh[:-holdout_last] if split == "train" else sh[-holdout_last:]
            else:
                part = sh if split == "train" else []
            if part:
                chosen[name] = part
        if not chosen:
            raise ValueError(f"no shards selected for split={split!r}")
        self.sources = [_Source(n, sh, self.root) for n, sh in sorted(chosen.items())]
        for s in self.sources:
            for i, f in enumerate(s.files):
                if not f.exists():
                    raise FileNotFoundError(f)
        w = np.array([weights.get(s.name, 0.0) if weights else s.tokens for s in self.sources], dtype=np.float64)
        if (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        self.probs = w / w.sum()
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, rank, 0x5eed])))
        self.cursor = [[0, 0] for _ in self.sources]    # [epoch, position within this rank's permutation]

    # ---- sampling
    @property
    def tokens_per_batch(self) -> int:
        return self.batch_size * self.seq_len

    @property
    def vocab_size(self) -> int:
        return int(self.manifest["tokenizer"]["vocab_size"])

    def _next_slot(self, k: int) -> tuple[int, int]:
        """(shard index, window start) of source k's next window for this rank."""
        src, cur = self.sources[k], self.cursor[k]
        off, cum, mine = src.plan(self.seed, cur[0], self.seq_len, self.rank, self.world_size)
        if cur[1] >= len(mine):
            cur[0], cur[1] = cur[0] + 1, 0
            off, cum, mine = src.plan(self.seed, cur[0], self.seq_len, self.rank, self.world_size)
        g = int(mine[cur[1]])
        cur[1] += 1
        si = int(np.searchsorted(cum, g, side="right")) - 1
        return si, off + (g - int(cum[si])) * self.seq_len

    def next_batch(self) -> np.ndarray:
        pick = self.rng.choice(len(self.sources), size=self.batch_size, p=self.probs)
        out = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
        for row, k in enumerate(pick):
            si, start = self._next_slot(int(k))
            out[row] = self.sources[int(k)].shard(si)[start:start + self.seq_len + 1]
        return out

    def windows_seen(self) -> dict[str, int]:
        """Windows served so far per source (epoch * windows-per-epoch + position), for logging."""
        res = {}
        for s, (e, p) in zip(self.sources, self.cursor):
            per = len(s.plan(self.seed, e, self.seq_len, self.rank, self.world_size)[2])
            res[s.name] = e * per + p
        return res

    # ---- exact resume
    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "cursor": [list(c) for c in self.cursor],
                "sources": [s.name for s in self.sources], "seed": self.seed, "seq_len": self.seq_len,
                "rank": self.rank, "world_size": self.world_size}

    def load_state_dict(self, st: dict) -> None:
        for k in ("sources", "seed", "seq_len", "world_size"):
            mine = [s.name for s in self.sources] if k == "sources" else getattr(self, k)
            if st[k] != mine:
                raise ValueError(f"loader state {k}={st[k]!r} does not match this loader ({mine!r})")
        self.rng.bit_generator.state = st["rng"]
        self.cursor = [list(c) for c in st["cursor"]]


class PrefetchLoader:
    """Background-thread batches as torch tensors (pinned if asked). Iterate or call next()."""

    def __init__(self, loader: TokenLoader, depth: int = 4, pin_memory: bool = False):
        self.loader, self.depth, self.pin = loader, depth, pin_memory
        self._consumed = loader.state_dict()
        self._q: queue.Queue | None = None
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._err: BaseException | None = None

    @property
    def rank(self) -> int:
        return self.loader.rank

    def _convert(self, arr: np.ndarray):
        try:
            import torch
        except ImportError:
            return arr
        t = torch.from_numpy(arr)
        return t.pin_memory() if self.pin and torch.cuda.is_available() else t

    def _start(self) -> None:
        self._q, self._stop = queue.Queue(maxsize=self.depth), threading.Event()
        q, stop = self._q, self._stop

        def work():
            try:
                while not stop.is_set():
                    arr = self.loader.next_batch()
                    item = (self._convert(arr), self.loader.state_dict())
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as e:  # noqa: BLE001  re-raised in the consumer
                self._err = e
                q.put(None)
        self._thread = threading.Thread(target=work, name="token-prefetch", daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = self._q = None

    def next(self):
        if self._thread is None:
            self._start()
        item = self._q.get()
        if item is None:
            raise RuntimeError("prefetch thread failed") from self._err
        batch, self._consumed = item
        return batch

    __next__ = next

    def __iter__(self):
        return self

    def state_dict(self) -> dict:
        return self._consumed

    def load_state_dict(self, st: dict) -> None:
        self.close()
        self.loader.load_state_dict(st)
        self._consumed = self.loader.state_dict()
