#!/usr/bin/env python3
"""Engram: a hashed n-gram memory for the scratch Llama. Many parameters, almost no compute.

Compute, not memory, limits how big a from-scratch model we can train (grow.py has the same starting point).
Engram adds parameters that cost a table lookup instead of a matrix product: at every position the last 2 and 3
tokens are hashed into a few rows of one big embedding table, the rows are projected to a key and a value, and
the value is added to the residual stream through a gate that the current hidden state controls.

Sources this follows (both read; docs/models/engram-ngram-memory.md says what was checked against what):
    paper      Cheng et al., "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language
               Models", arXiv 2601.07372 (sections 2 and 4.1, ablations in section 6)
    reference  github.com/deepseek-ai/Engram, engram_demo_v1.py (Apache-2.0): CompressedTokenizer,
               NgramHashMapping, MultiHeadEmbedding, Engram.forward
    runtime    llama.cpp src/models/deepseek41.cpp (engram_hash, build_engram) and conversion/deepseek41.py: the
               tensor and metadata layout `llama_cpp_export` writes

Per position t, for each Engram layer (a block index whose INPUT gets the memory):
    c            = token_map[token]                       compressed id: tokens that normalise alike share one
    mix_n        = c_t * m_0  XOR  c_{t-1} * m_1  XOR ... XOR  c_{t-n+1} * m_{n-1}       n = 2 .. max_ngram
    row_{n,k}    = mix_n mod prime_{n,k} + offset_{n,k}   `heads` hash heads per order, each its own prime size
    e            = concat of table[row_{n,k}]             (max_ngram - 1) * heads * head_dim values, 0 FLOPs
    key, value   = W_kv e                                 one fused matrix, key rows first
    gate         = sigmoid(ssqrt(<RMSNorm_q(h), RMSNorm_k(key)> / sqrt(d)))     ssqrt(x) = sign(x) sqrt(|x|)
    h            = h + gate * value                       (+ an optional causal depthwise conv of gate * value)
Positions before the sequence start hash the pad token. The multipliers are odd and bounded so that id * m never
overflows int64, which makes the int64 arithmetic here equal to llama.cpp's uint64.

    cfg   = EngramConfig(hidden_size=768, token_map=tuple(token_map_from_tokenizer("tokenizer.json")[0]),
                         layers=(1, 8), rows_per_head=80000)
    model = EngramLlama(LlamaForCausalLM(llama_cfg), cfg)            # model.lm is the untouched HF model
    dense = torch.optim.AdamW(model.dense_parameters(), ...)         # everything that costs FLOPs
    table = TableAdam(model)                                         # lazy Adam: only looked-up rows move
    loss.backward(); dense.step(); table.step(lr * 5)                # the paper: Adam, 5x lr, no weight decay

Where the table lives. Default: on the model's device, as a sparse-gradient nn.Embedding stepped by
torch.optim.SparseAdam. `host_table=True` keeps it in host RAM (HostTable): each step moves only the unique rows
it looks up to the device and applies the same lazy Adam to them on the CPU, so the table can be larger than the
GPU. A host table may be stored as float16 or bfloat16; its Adam moments stay float32 (a bf16 second moment stops
moving once (1 - beta2) * g^2 is below its 8-bit mantissa, and fp16 underflows g^2).

Accounting: `account(model)` separates the parameters that cost FLOPs (backbone + Engram projections) from the
table, which costs lookups. Training FLOPs stay 6 * flop_params * tokens (grow.train_flops); the table adds an
estimated 12 flops per looked-up value, reported next to it and never hidden in a zero.

The hashing, token-map, layout and accounting helpers need numpy only; the modules import torch lazily.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import pathlib
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grow import train_flops  # noqa: E402

SEED_STRIDE = 10007          # reference: the multipliers of layer L come from numpy's default_rng(seed + 10007 * L)
LLAMA_CPP_MAX_MULT = 8       # llama.cpp LLAMA_MAX_PLE_NGRAM: engram layers * max_ngram
LLAMA_CPP_MAX_HEADS = 64     # llama.cpp LLAMA_MAX_PLE_HEADS: engram layers * (max_ngram - 1) * heads
TABLE_TRAIN_FLOPS_PER_VALUE = 12   # estimate: 1 add to accumulate the gradient + ~11 for Adam on a touched value
# Unicode White_Space, the set the reference's Strip() removes (Python's str.strip() also takes U+001C..U+001F)
_WHITE_SPACE = "".join(map(chr, [9, 10, 11, 12, 13, 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029,
                                 0x202F, 0x205F, 0x3000]))


# ----------------------------------------------------------------------------- token compression (stdlib)
def normalise_token_text(text: str) -> str:
    """The reference CompressedTokenizer normaliser: NFKC, NFD, drop combining marks, lowercase, runs of
    space/tab/CR/LF to one space, strip. A token that is only such whitespace stays one space."""
    s = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    s = "".join(c.lower() for c in s if not unicodedata.category(c).startswith("M"))
    s = re.sub(r"[ \t\r\n]+", " ", s)
    return s if s == " " else s.strip(_WHITE_SPACE)


def build_token_map(texts, raw=None) -> tuple[list[int], int]:
    """(token id -> compressed id, number of compressed ids). `texts[i]` is token i decoded on its own; tokens whose
    normalised text is equal share an id, numbered in order of first appearance. A token that decodes to U+FFFD (part
    of a UTF-8 sequence) is keyed by its vocabulary string `raw[i]` instead, or kept distinct without `raw`."""
    keys: dict[str, int] = {}
    out = []
    for i, text in enumerate(texts):
        if "\ufffd" in text:
            key = raw[i] if raw is not None else f"\ufffd#{i}"
        else:
            key = normalise_token_text(text) or text
        out.append(keys.setdefault(key, len(keys)))
    return out, len(keys)


def token_map_from_tokenizer(path) -> tuple[list[int], int]:
    """build_token_map for a `tokenizers` tokenizer.json (needs the tokenizers package)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    n = tok.get_vocab_size(with_added_tokens=True)
    return build_token_map([tok.decode([i], skip_special_tokens=False) for i in range(n)],
                           [tok.id_to_token(i) for i in range(n)])


# ----------------------------------------------------------------------------- hash constants and layout
def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def engram_primes(n_layers: int, max_ngram: int, heads: int, rows_per_head: int) -> list[list[int]]:
    """[layer][(order - 2) * heads + head] bucket counts: for every order the search starts at `rows_per_head` and
    takes the next prime no head of any layer has used yet (reference find_next_prime)."""
    seen: set[int] = set()
    out = []
    for _ in range(n_layers):
        sizes = []
        for _ in range(max_ngram - 1):
            cur = rows_per_head - 1
            for _ in range(heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
        out.append(sizes)
    return out


def engram_multipliers(layer_ids, max_ngram: int, compressed_vocab: int, seed: int = 0) -> list[list[int]]:
    """[layer][shift] odd multipliers below int64 max / compressed_vocab, so compressed_id * multiplier fits int64.
    They are saved with the model: numpy does not promise the same stream in every release."""
    bound = max(1, (int(np.iinfo(np.int64).max) // compressed_vocab) // 2)
    out = []
    for layer_id in layer_ids:
        r = np.random.default_rng(seed + SEED_STRIDE * int(layer_id)).integers(0, bound, size=(max_ngram,), dtype=np.int64)
        out.append([int(v) * 2 + 1 for v in r])
    return out


@dataclasses.dataclass(frozen=True)
class EngramLayout:
    multipliers: tuple[tuple[int, ...], ...]   # [layer][shift]
    primes: tuple[tuple[int, ...], ...]        # [layer][column]: bucket count of the head
    offsets: tuple[tuple[int, ...], ...]       # [layer][column]: first table row of the head
    rows: int                                  # rows of the one table that holds every head of every layer
    compressed_vocab: int
    pad: int                                   # compressed id of the pad token


@dataclasses.dataclass(frozen=True)
class EngramConfig:
    hidden_size: int
    token_map: tuple[int, ...]            # token id -> compressed id; tuple(range(vocab)) disables compression
    layers: tuple[int, ...] = (1,)        # block indices; the memory is added to the INPUT of these blocks
    max_ngram: int = 3                    # orders 2 .. max_ngram
    heads: int = 8                        # hash heads per order
    head_dim: int = 16                    # width of one table row
    rows_per_head: int = 20000            # bucket counts are the next unused primes from here
    pad_id: int = 0                       # token id that stands in for the positions before the sequence start
    seed: int = 0
    gate: bool = True                     # False: h + value, no key (ablation)
    conv_kernel: int = 0                  # > 0 adds the paper's causal depthwise conv; llama.cpp's deepseek41 has none
    norm_eps: float = 1e-5

    def __post_init__(self):
        object.__setattr__(self, "token_map", tuple(int(t) for t in self.token_map))
        object.__setattr__(self, "layers", tuple(int(i) for i in self.layers))
        if not self.layers or list(self.layers) != sorted(set(self.layers)) or self.layers[0] < 0:
            raise ValueError(f"layers must be distinct, ascending block indices, got {self.layers}")
        if self.max_ngram < 2 or self.heads < 1 or self.head_dim < 1 or self.rows_per_head < 2:
            raise ValueError("need max_ngram >= 2, heads >= 1, head_dim >= 1, rows_per_head >= 2")
        if not self.token_map or min(self.token_map) < 0 or not 0 <= self.pad_id < len(self.token_map):
            raise ValueError("token_map must be non-empty and non-negative and pad_id must be a token id")
        if self.conv_kernel < 0:
            raise ValueError("conv_kernel must be >= 0")

    @property
    def n_cols(self) -> int:
        """Rows looked up per position and layer."""
        return (self.max_ngram - 1) * self.heads

    @property
    def mem_dim(self) -> int:
        return self.n_cols * self.head_dim

    @functools.cached_property
    def layout(self) -> EngramLayout:
        cvocab = max(self.token_map) + 1
        primes = engram_primes(len(self.layers), self.max_ngram, self.heads, self.rows_per_head)
        offsets, at = [], 0
        for per_layer in primes:
            row = []
            for p in per_layer:
                row.append(at)
                at += p
            offsets.append(row)
        mult = engram_multipliers(self.layers, self.max_ngram, cvocab, self.seed)
        return EngramLayout(tuple(map(tuple, mult)), tuple(map(tuple, primes)), tuple(map(tuple, offsets)), at, cvocab,
                            self.token_map[self.pad_id])

    def table_params(self) -> int:
        return self.layout.rows * self.head_dim

    def dense_params_per_layer(self) -> int:
        """Parameters of one Engram layer that cost FLOPs: the fused key/value projection, the two gate gains and
        the optional conv (depthwise kernel + its norm gain)."""
        d = self.hidden_size
        n = self.mem_dim * d * (2 if self.gate else 1) + (2 * d if self.gate else 0)
        return n + (self.conv_kernel * d + d if self.conv_kernel else 0)

    def dense_params(self) -> int:
        return len(self.layers) * self.dense_params_per_layer()

    def to_dict(self) -> dict:
        return {**dataclasses.asdict(self), "token_map": list(self.token_map), "layers": list(self.layers)}

    @classmethod
    def from_dict(cls, d: dict) -> "EngramConfig":
        return cls(**d)


def rows_for_table_params(table_params: float, n_layers: int, max_ngram: int, heads: int, head_dim: int) -> int:
    """rows_per_head that gives about `table_params` table parameters (the primes land slightly above)."""
    return max(2, round(table_params / (n_layers * (max_ngram - 1) * heads * head_dim)))


def llama_params(vocab: int, d: int, ffn: int, layers: int, heads: int, kv_heads: int) -> int:
    """Parameters of the scratch Llama: tied embedding, bias-free GQA attention, SwiGLU, two norms per block, final norm."""
    kv = kv_heads * (d // heads)
    return vocab * d + layers * (2 * d * d + 2 * d * kv + 3 * d * ffn + 2 * d) + d


def ffn_for_equal_flops(base_ffn: int, d: int, layers: int, extra_params: int, multiple: int = 1) -> int:
    """The widest SwiGLU with which the backbone plus `extra_params` (Engram's projections) has no more parameters
    than the plain model, so that the memory is paid for in FLOPs instead of coming on top. `multiple` rounds it
    down (llama.cpp block quants need rows that are multiples of 32, k-quants of 256)."""
    ffn = base_ffn - math.ceil(extra_params / (3 * d * layers))
    ffn -= ffn % max(1, multiple)
    if ffn < 1:
        raise ValueError("the Engram projections cost more than the whole FFN")
    return ffn


# ----------------------------------------------------------------------------- hashing
def ngram_rows_np(ids, cfg: EngramConfig, layer: int = 0, prev=None) -> np.ndarray:
    """Table rows of ONE Engram layer (its position in cfg.layers): ids [B, T] -> int64 [B, T, n_cols].
    `prev` [B, max_ngram - 1] holds the tokens before ids[:, 0], oldest first; a negative entry, or prev=None, is a
    position before the sequence start. This is the reference NgramHashMapping._get_ngram_hashes plus `prev`."""
    lay = cfg.layout
    tmap = np.asarray(cfg.token_map, dtype=np.int64)
    x = tmap[np.asarray(ids, dtype=np.int64)]
    b, t = x.shape
    n = cfg.max_ngram
    hist = np.full((b, n - 1), lay.pad, dtype=np.int64)
    if prev is not None:
        p = np.asarray(prev, dtype=np.int64)
        hist = np.where(p < 0, lay.pad, tmap[np.maximum(p, 0)])
    ext = np.concatenate([hist, x], axis=1)
    mult, primes, offsets = lay.multipliers[layer], lay.primes[layer], lay.offsets[layer]
    mix = ext[:, n - 1:] * mult[0]
    out = np.empty((b, t, cfg.n_cols), dtype=np.int64)
    for k in range(1, n):
        mix = np.bitwise_xor(mix, ext[:, n - 1 - k:n - 1 - k + t] * mult[k])
        for h in range(cfg.heads):
            col = (k - 1) * cfg.heads + h
            out[:, :, col] = mix % primes[col] + offsets[col]
    return out


def ngram_rows(ids, token_map, multipliers, primes, offsets, pad: int, heads: int, prev=None):
    """The same hash in torch for every Engram layer at once: ids [B, T] -> int64 [layers, B, T, n_cols].
    token_map [vocab], multipliers [layers, max_ngram], primes / offsets [layers, n_cols] are int64 tensors."""
    import torch
    x = token_map[ids]
    n_layers, n = multipliers.shape
    t = x.shape[1]
    if prev is None:
        hist = x.new_full((x.shape[0], n - 1), pad)
    else:
        hist = torch.where(prev < 0, x.new_tensor(pad), token_map[prev.clamp_min(0)])
    ext = torch.cat([hist, x], dim=1)
    mix = ext[:, n - 1:].unsqueeze(0) * multipliers[:, 0].view(n_layers, 1, 1)
    out = []
    for k in range(1, n):
        mix = mix ^ (ext[:, n - 1 - k:n - 1 - k + t].unsqueeze(0) * multipliers[:, k].view(n_layers, 1, 1))
        cols = slice((k - 1) * heads, k * heads)
        out.append(mix.unsqueeze(-1) % primes[:, cols].view(n_layers, 1, 1, heads)
                   + offsets[:, cols].view(n_layers, 1, 1, heads))
    return torch.cat(out, dim=-1)


# ----------------------------------------------------------------------------- modules (torch)
def _rms(x, eps: float):
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()


def _modules():
    """Build the torch classes on first use, so the helpers above import without torch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class EngramLayer(nn.Module):
        """Projection, gate and injection of one Engram layer. `kv.weight` rows [0, d) make the key and rows
        [d, 2d) the value, the layout of llama.cpp's blk.N.engram_kv with one residual stream (hc_mult = 1)."""

        def __init__(self, cfg: EngramConfig):
            super().__init__()
            d = cfg.hidden_size
            self.d, self.eps, self.has_gate, self.kernel = d, cfg.norm_eps, cfg.gate, cfg.conv_kernel
            self.kv = nn.Linear(cfg.mem_dim, d * (2 if cfg.gate else 1), bias=False)
            nn.init.normal_(self.kv.weight, std=0.02)
            if cfg.gate:
                self.q_weight = nn.Parameter(torch.ones(d))     # RMSNorm gain of the hidden state (query)
                self.k_weight = nn.Parameter(torch.ones(d))     # RMSNorm gain of the key
            if cfg.conv_kernel:
                # the paper's ShortConv: SiLU(conv(RMSNorm(v))) + v, causal, dilation = max n-gram order, starts at zero
                self.dilation = cfg.max_ngram
                self.conv_weight = nn.Parameter(torch.zeros(d, 1, cfg.conv_kernel))
                self.conv_norm = nn.Parameter(torch.ones(d))

        def gate(self, h, key):
            """sigmoid(ssqrt(<RMSNorm(h), RMSNorm(key)> / sqrt(d))) in float32: [..., 1], in (0, 1)."""
            q = _rms(h.float(), self.eps) * self.q_weight
            k = _rms(key.float(), self.eps) * self.k_weight
            dot = (q * k).sum(-1, keepdim=True) / math.sqrt(self.d)
            return torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))

        def forward(self, h, e):
            """h [B, T, d] hidden states, e [B, T, mem_dim] looked-up rows -> h plus the gated memory."""
            kv = self.kv(e.to(self.kv.weight.dtype))
            if self.has_gate:
                key, value = kv.split(self.d, dim=-1)
                value = self.gate(h, key).to(value.dtype) * value
            else:
                value = kv
            if self.kernel:
                t = value.shape[1]
                x = (_rms(value.float(), self.eps) * self.conv_norm).to(value.dtype).transpose(1, 2)
                y = F.conv1d(x, self.conv_weight.to(x.dtype), padding=(self.kernel - 1) * self.dilation,
                             dilation=self.dilation, groups=self.d)[..., :t]
                value = value + F.silu(y).transpose(1, 2)
            return h + value.to(h.dtype)

    class HostTable(nn.Module):
        """The table kept in host RAM whatever device the model moves to. `forward(rows)` sends only the unique rows
        of this step to the device; `step` applies lazy Adam (the update of torch.optim.SparseAdam) to them."""

        def __init__(self, rows: int, dim: int, dtype=torch.float32):
            super().__init__()
            self.register_buffer("weight", torch.empty(rows, dim, dtype=dtype))
            self.m = self.v = None        # float32 Adam moments, allocated by the first step
            self.t = 0
            self._pending: list = []

        def _apply(self, fn, recurse=True):      # .to() / .cuda() / .half() leave the table where it is
            return self

        def forward(self, rows):
            uniq, inv = torch.unique(rows, return_inverse=True)
            idx = uniq.cpu()
            active = self.weight.index_select(0, idx).to(device=rows.device, dtype=torch.float32)
            if torch.is_grad_enabled():
                active.requires_grad_()
                self._pending.append((idx, active))
            return F.embedding(inv, active)

        def zero_grad(self) -> None:
            """Forget gradients that were already backpropagated. Rows of a forward that has not had its backward
            yet are kept, so the usual forward / zero_grad / backward / step order works."""
            self._pending = [(i, a) for i, a in self._pending if a.grad is None]

        def step(self, lr: float, betas=(0.9, 0.95), eps: float = 1e-8, grad_scale: float = 1.0) -> bool:
            """Update the rows looked up since the last step. False if there was nothing to do or a gradient was
            not finite (the step is skipped, as GradScaler would)."""
            done = [(i, a.grad) for i, a in self._pending if a.grad is not None]
            self._pending.clear()
            if not done:
                return False
            if len(done) == 1:
                idx, g = done[0][0], done[0][1].float().cpu()
            else:                           # several forwards before one step: sum the gradients per row
                idx, inv = torch.unique(torch.cat([i for i, _ in done]), return_inverse=True)
                g = torch.zeros(len(idx), self.weight.shape[1]).index_add_(
                    0, inv, torch.cat([x.float().cpu() for _, x in done]))
            if grad_scale != 1.0:
                g = g / grad_scale
            if not bool(torch.isfinite(g).all()):
                return False
            if self.m is None:
                self.m = torch.zeros(self.weight.shape, dtype=torch.float32)
                self.v = torch.zeros(self.weight.shape, dtype=torch.float32)
            self.t += 1
            b1, b2 = betas
            m = self.m.index_select(0, idx).mul_(b1).add_(g, alpha=1 - b1)
            v = self.v.index_select(0, idx).mul_(b2).addcmul_(g, g, value=1 - b2)
            self.m[idx], self.v[idx] = m, v
            step_size = lr * math.sqrt(1 - b2 ** self.t) / (1 - b1 ** self.t)
            p = self.weight.index_select(0, idx).float().addcdiv_(m, v.sqrt().add_(eps), value=-step_size)
            self.weight[idx] = p.to(self.weight.dtype)
            return True

        def host_bytes(self) -> int:
            n = self.weight.numel() * self.weight.element_size()
            return n + (0 if self.m is None else 2 * self.m.numel() * 4)

        def opt_state(self) -> dict:
            return {"t": self.t, "m": self.m, "v": self.v}

        def load_opt_state(self, st: dict) -> None:
            self.t, self.m, self.v = st["t"], st["m"], st["v"]

    class EngramLlama(nn.Module):
        """An HF LlamaForCausalLM plus Engram. `lm` keeps its own parameter names (save it with save_pretrained as
        before); the table is `table.weight` and the per-layer projections `engram.<i>.*`, in cfg.layers order.
        Call this module, not `lm`: the memory is injected by forward pre-hooks on the chosen blocks. One process
        per model (the hooks do not follow nn.DataParallel replicas)."""

        def __init__(self, lm, cfg: EngramConfig, *, host_table: bool = False, table_dtype=torch.float32):
            super().__init__()
            n_blocks = len(lm.model.layers)
            if cfg.layers[-1] >= n_blocks:
                raise ValueError(f"Engram layer {cfg.layers[-1]} does not exist in a {n_blocks}-block model")
            if cfg.hidden_size != lm.config.hidden_size or len(cfg.token_map) != lm.config.vocab_size:
                raise ValueError("EngramConfig hidden_size / token_map do not match the model")
            if table_dtype != torch.float32 and not host_table:
                raise ValueError("a float16 / bfloat16 table needs host_table=True (SparseAdam steps float32)")
            self.lm, self.cfg = lm, cfg
            lay = cfg.layout
            self.register_buffer("token_map", torch.tensor(cfg.token_map, dtype=torch.long))
            self.register_buffer("multipliers", torch.tensor(lay.multipliers, dtype=torch.long))
            self.register_buffer("primes", torch.tensor(lay.primes, dtype=torch.long))
            self.register_buffer("offsets", torch.tensor(lay.offsets, dtype=torch.long))
            gen = torch.Generator().manual_seed(cfg.seed)
            init = torch.randn(lay.rows, cfg.head_dim, generator=gen) * 0.02
            if host_table:
                self.table = HostTable(lay.rows, cfg.head_dim, table_dtype)
                self.table.weight.copy_(init)
            else:
                self.table = nn.Embedding(lay.rows, cfg.head_dim, sparse=True, _weight=init)
            self.engram = nn.ModuleList(EngramLayer(cfg) for _ in cfg.layers)
            self._mem = None
            for j, il in enumerate(cfg.layers):
                lm.model.layers[il].register_forward_pre_hook(functools.partial(self._inject, j), with_kwargs=True)

        @property
        def host_table(self) -> bool:
            return isinstance(self.table, HostTable)

        def dense_parameters(self):
            """Every parameter except the table: the ones AdamW steps and gradient clipping sees."""
            return [p for n, p in self.named_parameters() if not n.startswith("table.")]

        def rows(self, input_ids, prev=None):
            """[layers, B, T, n_cols] table rows for these tokens."""
            return ngram_rows(input_ids, self.token_map, self.multipliers, self.primes, self.offsets,
                              self.cfg.layout.pad, self.cfg.heads, prev)

        def _inject(self, j, _module, args, kwargs):
            if self._mem is None:
                raise RuntimeError("call EngramLlama, not its .lm: the blocks expect the n-gram memory of this batch")
            if args:
                return (self.engram[j](args[0], self._mem[j]),) + tuple(args[1:]), kwargs
            return args, {**kwargs, "hidden_states": self.engram[j](kwargs["hidden_states"], self._mem[j])}

        def forward(self, input_ids, prev=None, **kw):
            """Like lm(input_ids=...). `prev` [B, max_ngram - 1]: the tokens before input_ids[:, 0] when the
            sequence is fed in pieces (negative = before the start)."""
            self._mem = self.table(self.rows(input_ids, prev)).flatten(-2)       # [layers, B, T, mem_dim]
            try:
                return self.lm(input_ids=input_ids, **kw)
            finally:
                self._mem = None

    class TableAdam:
        """Lazy Adam for the table of an EngramLlama, wherever it lives: only rows looked up since the last step
        move, and so do only their moments. No weight decay. betas default to the backbone's (0.9, 0.95): with a
        global step count, beta2 = 0.999 would make the first update of a late-seen row about 3x the learning rate."""

        def __init__(self, model, betas=(0.9, 0.95), eps: float = 1e-8):
            self.table, self.betas, self.eps = model.table, betas, eps
            self.opt = (None if model.host_table else
                        torch.optim.SparseAdam([model.table.weight], lr=1e-3, betas=betas, eps=eps))

        def step(self, lr: float, scaler=None) -> None:
            """`scaler`: the torch.amp.GradScaler of the step, if it is enabled (call its update() afterwards)."""
            if self.opt is None:
                self.table.step(lr, self.betas, self.eps, scaler.get_scale() if scaler is not None else 1.0)
                return
            for g in self.opt.param_groups:
                g["lr"] = lr
            if scaler is not None:
                scaler.step(self.opt)
            else:
                self.opt.step()

        def zero_grad(self) -> None:
            if self.opt is None:
                self.table.zero_grad()
            else:
                self.opt.zero_grad(set_to_none=True)

        def state_dict(self) -> dict:
            return self.table.opt_state() if self.opt is None else self.opt.state_dict()

        def load_state_dict(self, st: dict) -> None:
            if self.opt is None:
                self.table.load_opt_state(st)
            else:
                self.opt.load_state_dict(st)

    return EngramLayer, HostTable, EngramLlama, TableAdam


def __getattr__(name: str):
    if name in ("EngramLayer", "HostTable", "EngramLlama", "TableAdam"):
        classes = dict(zip(("EngramLayer", "HostTable", "EngramLlama", "TableAdam"), _modules()))
        globals().update(classes)
        return classes[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ----------------------------------------------------------------------------- accounting
def account_config(cfg: EngramConfig, backbone_params: int) -> dict:
    """Parameters and compute of a backbone with `backbone_params` parameters plus this Engram configuration.
    flop_params is what 6 * N * T (training) and 2 * N (inference, per token) count; the table is separate."""
    n_layers = len(cfg.layers)
    dense, table = cfg.dense_params(), cfg.table_params()
    flop = backbone_params + dense
    values = n_layers * cfg.mem_dim
    return {
        "backbone_params": backbone_params, "engram_dense_params": dense, "flop_params": flop,
        "table_params": table, "table_rows": cfg.layout.rows, "total_params": flop + table,
        "table_over_flop_params": table / flop,
        "lookups_per_token": n_layers * cfg.n_cols, "table_values_per_token": values,
        "train_flops_per_token": train_flops(flop, 1), "infer_flops_per_token": 2.0 * flop,
        # estimate, on top of train_flops_per_token: the gradient add and the Adam update of every looked-up value
        "table_train_flops_per_token_est": float(TABLE_TRAIN_FLOPS_PER_VALUE * values),
        "table_bytes": {"float32": 4 * table, "bfloat16": 2 * table, "float16": 2 * table},
    }


def account(model) -> dict:
    """account_config for a built EngramLlama, from its actual parameter tensors."""
    backbone = sum(p.numel() for p in model.lm.parameters())
    out = account_config(model.cfg, backbone)
    dense = sum(p.numel() for p in model.engram.parameters())
    if dense != out["engram_dense_params"] or model.table.weight.numel() != out["table_params"]:
        raise AssertionError("EngramConfig accounting disagrees with the built model")
    return out


# ----------------------------------------------------------------------------- llama.cpp layout
def llama_cpp_export(model, arch: str = "llama") -> tuple[dict, dict]:
    """(GGUF metadata, tensors) for the Engram part, in the layout llama.cpp's deepseek41 loader reads
    (src/models/deepseek41.cpp, conversion/deepseek41.py) with a single residual stream (hc_mult = 1):

        per_layer_token_embd.weight   [rows, head_dim]       every head of every layer back to back, read lazily
        blk.N.engram_kv.weight        [2 * d, mem_dim]       key rows first, then value rows
        blk.N.engram_gate.weight      [d]                    q_weight * k_weight, the two RMSNorm gains folded
        <arch>.ple.* / <arch>.engram.*                       hash constants, pad token id and the token map

    llama.cpp's `llama` architecture does not read these yet; docs/models/engram-ngram-memory.md lists the addition.
    Only the gated, conv-free variant maps onto build_engram."""
    cfg, lay = model.cfg, model.cfg.layout
    if not cfg.gate or cfg.conv_kernel:
        raise ValueError("llama.cpp's Engram graph has a gate and no conv: export needs gate=True, conv_kernel=0")
    if len(cfg.layers) * cfg.max_ngram > LLAMA_CPP_MAX_MULT or len(cfg.layers) * cfg.n_cols > LLAMA_CPP_MAX_HEADS:
        raise ValueError(f"llama.cpp holds at most {LLAMA_CPP_MAX_MULT} multipliers and {LLAMA_CPP_MAX_HEADS} heads "
                         "over all Engram layers")
    if lay.rows > 2 ** 31 - 1:
        raise ValueError("llama.cpp row ids are int32")
    meta = {
        f"{arch}.ple.layers": list(cfg.layers),
        f"{arch}.ple.ngram_size": cfg.max_ngram,
        f"{arch}.ple.heads_per_ngram": cfg.heads,
        f"{arch}.embedding_length_per_layer_input": cfg.head_dim,
        f"{arch}.ple.layer_multipliers": [m for row in lay.multipliers for m in row],
        f"{arch}.ple.head_offsets": [o for row in lay.offsets for o in row],
        f"{arch}.ple.head_vocab_sizes": [p for row in lay.primes for p in row],
        f"{arch}.engram.pad_token_id": cfg.pad_id,
        f"{arch}.engram.token_map": list(cfg.token_map),
    }
    tensors = {"per_layer_token_embd.weight": model.table.weight.detach()}
    for j, il in enumerate(cfg.layers):
        layer = model.engram[j]
        tensors[f"blk.{il}.engram_kv.weight"] = layer.kv.weight.detach()
        tensors[f"blk.{il}.engram_gate.weight"] = (layer.q_weight * layer.k_weight).detach().float()
    return meta, tensors
