#!/usr/bin/env python3
"""Offloaded block-coordinate FULL fine-tuning: train a causal LM that is far bigger than the GPU.

    from offload_ft import OffloadConfig, OffloadFT
    eng = OffloadFT.from_pretrained("Qwen/Qwen3-4B", OffloadConfig(granularity="stripe", head="streamed"))
    for x, y, att in batches:                    # CPU LongTensors; y is -100 where no loss is taken
        loss, n = eng.forward_backward(x, y, att)  # one micro-batch; call several times to accumulate
        eng.step()                                 # AdamW on the active block; switches block every K steps
    eng.save_pretrained(out_dir)                 # a plain HF checkpoint (bf16)

    python tools/training/offload_ft.py --base Qwen/Qwen3-4B --train-file chat.jsonl --out DIR   # small CLI

Three pieces (docs/models/offload-full-ft.md; systems-roadmap.md D8 + D14):

* Block-coordinate optimisation (BAdam arXiv 2404.02827, LISA arXiv 2403.17919). The parameters are split
  into blocks (a decoder layer, half a layer, one weight matrix, a row range of the embedding / LM head, or
  with granularity="stripe" the same slice of rows of every weight matrix in every layer).
  Exactly one block is trainable at a time: only it has an fp32 master copy, a gradient and AdamW state.
  After K optimizer steps the master is stored back and the next block takes over. Every block is trained
  once per sweep, so this is full fine-tuning, not an adapter.
* fp32 masters that survive the switch. Rounding a master to bf16 at every switch drops every update
  smaller than half a bf16 step (2^-9 of the weight), which at fine-tuning learning rates is a large part of
  them. With `master_bits=32` (default) the host keeps the low 16 bits of each trained master next to the
  bf16 weights (2 more bytes per trained parameter of ordinary host RAM, allocated when a layer is first
  trained): the GPU still streams bf16 only, and re-activating a block restores its fp32 master bit for
  bit. This is the precision of ordinary mixed-precision training (fp32 master, bf16 compute).
  `master_bits=16` keeps bf16 only and rounds (`writeback` = nearest or stochastic).
* Layer-weight streaming (stream_offload.py, D14). All frozen decoder layers live as bf16 in PINNED host
  RAM (one exact-size buffer per layer). A layer is copied to the GPU one layer ahead of where the
  computation is, on a side CUDA stream, into a small fixed pool of GPU slots; CUDA events order the copy
  against the main stream, so the host never blocks and the copy overlaps the previous layer's compute.
  This engine drives the streamer itself (its backward is not autograd's), takes a layer out of it while
  that layer is the trainable block, and writes the trained weights back into the host copy.

One micro-batch:

1. Forward under no_grad through the model's own forward (hooks stream the weights and keep each layer's
   input as an activation checkpoint, but only from the lowest trainable layer upwards).
2. Loss on the answer positions only, the LM head applied to `ce_chunk` positions at a time, so the
   (positions x vocabulary) logits never exist at once. Gives dL/dh at the top.
3. Backward by hand, top layer first: re-fetch the layer (reverse order, prefetched), recompute it with a
   graph from its checkpoint, and take a vector-Jacobian product. It STOPS at the lowest trainable layer:
   nothing below it is recomputed or back-propagated, and that layer does not compute dL/dx either.
   Averaged over a sweep this is about half of the recompute + backward of ordinary checkpointed training.
   (A stripe block touches every layer, so its backward always runs to the bottom layer.)

What is on the GPU at any time: the active block (fp32 master + gradient + AdamW state), `stream_buffers`
layers (default 2), optional `resident_layers` top layers, the activation checkpoints, one chunk of logits,
and the LM head (resident, or fetched only for step 2 with `head="streamed"`).

Scope: HF decoder-only LMs whose body is `model.model` with `.layers` and a final `.norm`, and a bias-free
LM head (Llama, Qwen2, Qwen3 and similar). Layers run without dropout. Needs CUDA.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import pathlib
import random
import sys
import time

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # the schedule and the partition are plain Python and stay importable (CI has no torch)
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

ORDERS = ("ascending", "descending", "random")
GRANULARITIES = ("layer", "sublayer", "matrix", "stripe")
STATE_VERSION = 1


# --------------------------------------------------------------------------------------------------------
# Block schedule and partition (no torch)
# --------------------------------------------------------------------------------------------------------
class BlockSchedule:
    """Which block is active. Every block is visited once per sweep.

    ascending: bottom (input side) to top; descending: top to bottom; random: a new permutation per sweep.
    """

    def __init__(self, n_blocks: int, order: str = "random", seed: int = 0) -> None:
        if n_blocks < 1:
            raise ValueError("need at least one block")
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        self.n, self.order = n_blocks, order
        self._rng = random.Random(seed)
        self.sweep, self.pos = 0, 0
        self._perm = self._make()

    def _make(self) -> list[int]:
        idx = list(range(self.n))
        if self.order == "descending":
            idx.reverse()
        elif self.order == "random":
            self._rng.shuffle(idx)
        return idx

    @property
    def current(self) -> int:
        return self._perm[self.pos]

    def advance(self) -> int:
        self.pos += 1
        if self.pos >= self.n:
            self.pos, self.sweep, self._perm = 0, self.sweep + 1, self._make()
        return self.current

    def state_dict(self) -> dict:
        return {"n": self.n, "order": self.order, "sweep": self.sweep, "pos": self.pos,
                "perm": list(self._perm), "rng": self._rng.getstate()}

    def load_state_dict(self, sd: dict) -> None:
        if sd["n"] != self.n or sd["order"] != self.order:
            raise ValueError(f"schedule mismatch: saved {sd['n']} blocks/{sd['order']}, have {self.n}/{self.order}")
        self.sweep, self.pos, self._perm = sd["sweep"], sd["pos"], list(sd["perm"])
        st = sd["rng"]
        self._rng.setstate((st[0], tuple(st[1]), st[2]))


@dataclasses.dataclass(frozen=True)
class Block:
    """One coordinate block. `layer` is the lowest decoder layer it touches and orders blocks bottom to top:
    -1 embedding rows, 0..L-1 decoder layers, L head rows. `params` are names relative to the decoder layer;
    `rows` is a row range of the embedding / head matrix, or (s, D) for stripe s of D."""
    name: str
    kind: str                         # "layer" | "stripe" | "embed" | "head"
    layer: int
    numel: int
    params: tuple = ()
    rows: tuple = (0, 0)
    with_norm: bool = False           # the final norm is trained together with this block


def partition_layer(params: list, granularity: str) -> list:
    """Split one decoder layer's parameters into blocks. `params` = [(name, numel, ndim)] in module order.

    layer: one block. sublayer: attention half (attention + its input norm) and MLP half. matrix: every
    weight matrix is its own block; 1-D tensors (biases, norm scales) join the matrix before them.
    Returns [(suffix, [names])]; every parameter is in exactly one block.
    """
    if granularity not in ("layer", "sublayer", "matrix"):
        raise ValueError("partition_layer splits by layer, sublayer or matrix")
    params = [p[:3] for p in params]
    names = [n for n, _, _ in params]
    if granularity == "layer" or len(names) < 2:
        return [("", names)]
    if granularity == "sublayer":
        attn = [n for n in names if "attn" in n.split(".")[0] or n.startswith("input_layernorm")]
        mlp = [n for n in names if n not in attn]
        return [("attn", attn), ("mlp", mlp)] if attn and mlp else [("", names)]
    out, pending = [], []
    for n, _, ndim in params:
        if ndim >= 2:
            out.append((n.rsplit(".", 1)[0], [n] + pending))
            pending = []
        elif out:
            out[-1][1].append(n)
        else:
            pending.append(n)
    if pending:                        # a layer with no matrix at all
        out.append(("", pending))
    return out


def partition_rows(n_rows: int, row_numel: int, max_numel: int, chunks: int = 0) -> list:
    """Row ranges of an embedding / head matrix, each at most `max_numel` parameters (or exactly `chunks`)."""
    if chunks <= 0:
        chunks = max(1, math.ceil(n_rows * row_numel / max(1, max_numel)))
    chunks = min(chunks, n_rows)
    step = math.ceil(n_rows / chunks)
    return [(r, min(n_rows, r + step)) for r in range(0, n_rows, step)]


def stripe_rows(n_rows: int, s: int, d: int) -> tuple:
    """Row range of stripe s of d for a matrix with n_rows output rows (empty when n_rows < d for some s)."""
    return s * n_rows // d, (s + 1) * n_rows // d


def build_blocks(layer_params: list, granularity: str, *, norm_numel: int = 0, embed: tuple | None = None,
                 head: tuple | None = None, embed_chunks: int = 0, stripes: int = 0) -> list:
    """All blocks, bottom to top. layer_params[l] = [(name, numel, ndim[, rows])]; embed/head = (rows, dim) or None.

    stripe: block s is rows stripe_rows(rows, s, D) of every matrix of every layer, plus every 1-D tensor
    (norm scales, biases; they are tiny and train with every stripe). D = `stripes`, default the layer count,
    which makes a stripe as big as a layer.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    if not layer_params:
        raise ValueError("model has no decoder layers")
    blocks: list[Block] = []
    if granularity == "stripe":
        d = stripes or len(layer_params)
        vec = sum(p[1] for params in layer_params for p in params if p[2] < 2) + norm_numel
        for s in range(d):
            mat = 0
            for params in layer_params:
                for p in params:
                    if p[2] >= 2:
                        a, z = stripe_rows(p[3], s, d)
                        mat += (z - a) * (p[1] // p[3])
            blocks.append(Block(name=f"stripe.{s}", kind="stripe", layer=0, numel=mat + vec, rows=(s, d),
                                with_norm=norm_numel > 0))
    else:
        for li, params in enumerate(layer_params):
            size = {p[0]: p[1] for p in params}
            for suffix, names in partition_layer(params, granularity):
                blocks.append(Block(name=f"layer.{li}" + (f".{suffix}" if suffix else ""), kind="layer", layer=li,
                                    numel=sum(size[n] for n in names), params=tuple(names)))
        top = blocks[-1]               # the final norm (a few thousand scales) trains with the top block
        blocks[-1] = dataclasses.replace(top, with_norm=norm_numel > 0, numel=top.numel + norm_numel)
    biggest = max(b.numel for b in blocks)
    n_layers = len(layer_params)
    if embed is not None:
        rows, dim = embed
        blocks = [Block(name=f"embed[{a}:{b}]", kind="embed", layer=-1, numel=(b - a) * dim, rows=(a, b))
                  for a, b in partition_rows(rows, dim, biggest, embed_chunks)] + blocks
    if head is not None:
        rows, dim = head
        blocks += [Block(name=f"head[{a}:{b}]", kind="head", layer=n_layers, numel=(b - a) * dim, rows=(a, b))
                   for a, b in partition_rows(rows, dim, biggest, embed_chunks)]
    return blocks


@dataclasses.dataclass
class OffloadConfig:
    # block-coordinate optimisation
    block_steps: int = 50             # K: optimizer steps per block
    order: str = "random"             # ascending | descending | random (a new permutation per sweep)
    granularity: str = "layer"        # layer | sublayer | matrix (finer = less GPU memory) | stripe (rows of
                                      # every matrix in every layer: every layer learns at every step)
    stripes: int = 0                  # stripe: number of stripes D (0 = the layer count: a stripe is layer-sized)
    train_embeddings: bool = False    # also train the embedding / LM head, as row-range blocks
    embed_chunks: int = 0             # row-range blocks per matrix (0 = no block bigger than a decoder block)
    seed: int = 0
    # optimizer (a fresh one for every block, as in BAdam)
    lr: float = 1e-4                  # one block moves at a time, so the useful rate is several times a plain
                                      # full fine-tuning rate (3e-4 was best in the 150-step sweep, see the docs)
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0         # matrices only
    max_grad_norm: float = 1.0        # 0 = no clipping
    optimizer: str = "adamw"          # adamw (fused, fp32 state) | adamw8bit (bitsandbytes, 2 B/param state)
    # weight streaming
    stream_buffers: int = 2           # GPU slots for streamed layers (2 = the layer in use + one prefetched)
    resident_layers: int = 0          # keep this many TOP decoder layers on the GPU (>= n_layers: no streaming)
    head: str = "resident"            # resident | streamed (LM head on the GPU only while the loss is computed)
    # numerics
    ce_chunk: int = 256               # answer positions per LM-head / cross-entropy chunk
    master_bits: int = 32             # 32: fp32 masters survive block switches exactly (16-bit residual in
                                      # host RAM); 16: masters are rounded to bf16 at every switch
    writeback: str = "nearest"        # with master_bits=16: nearest | stochastic (unbiased) rounding
    storage_dtype: str = "bfloat16"   # bfloat16, or float32 (no autocast; exact, for tests and tiny models)
    early_stop: bool = True           # False: back-propagate to the bottom anyway (reference behaviour)

    def validate(self) -> None:
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        if self.granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}")
        if self.optimizer not in ("adamw", "adamw8bit"):
            raise ValueError("optimizer must be adamw or adamw8bit")
        if self.head not in ("resident", "streamed"):
            raise ValueError("head must be resident or streamed")
        if self.writeback not in ("nearest", "stochastic"):
            raise ValueError("writeback must be nearest or stochastic")
        if self.storage_dtype not in ("bfloat16", "float32"):
            raise ValueError("storage_dtype must be bfloat16 or float32")
        if self.master_bits not in (16, 32):
            raise ValueError("master_bits must be 16 or 32")
        if self.block_steps < 1 or self.ce_chunk < 1 or self.stream_buffers < 0 or self.resident_layers < 0:
            raise ValueError("block_steps and ce_chunk must be >= 1; stream_buffers and resident_layers >= 0")
        if self.stripes < 0:
            raise ValueError("stripes must be >= 0")


# --------------------------------------------------------------------------------------------------------
# fp32 masters <-> bf16 storage
# --------------------------------------------------------------------------------------------------------
def stochastic_round_to_bf16(x, generator=None):
    """Unbiased rounding of fp32 to bfloat16: E[result] == x. Returns a bf16 tensor.

    bf16 is the top 16 bits of fp32, so adding uniform noise to the low 16 bits of the bit pattern and
    truncating rounds the magnitude up with probability equal to the discarded fraction.
    """
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, device=x.device, dtype=torch.int32, generator=generator)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def split_fp32(x):
    """fp32 -> (bf16 rounded to nearest, low 16 bits as int16) such that join_fp32 gives x back exactly.

    The bf16 part is what frozen layers compute with; the low bits stay in host RAM.
    """
    bits = x.contiguous().view(torch.int32)
    hi = ((bits + 0x8000) >> 16).to(torch.int16).view(torch.bfloat16)        # round half away from zero
    lo = (((bits & 0xFFFF) ^ 0x8000) - 0x8000).to(torch.int16)
    return hi, lo


def join_fp32(hi, lo):
    """Exact inverse of split_fp32."""
    lo32 = lo.to(torch.int32) & 0xFFFF
    top = hi.contiguous().view(torch.int16).to(torch.int32) - (lo32 >> 15)   # undo the round-up
    return ((top << 16) | lo32).view(torch.float32)


def _stream_offload():
    """stream_offload.py (next to this file): pinned host copies, GPU slots and the side-stream copies."""
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import stream_offload
    return stream_offload


# --------------------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------------------
class OffloadFT:
    """Block-coordinate full fine-tuning with the frozen layers streamed from pinned host RAM."""

    RESIDUAL_FILE = "offload_residual.safetensors"

    def __init__(self, model, cfg: OffloadConfig | None = None, device="cuda") -> None:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("OffloadFT needs PyTorch with CUDA")
        self.cfg = cfg = cfg or OffloadConfig()
        cfg.validate()
        self.model, self.device = model, torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.bfloat16 if cfg.storage_dtype == "bfloat16" else torch.float32
        self.body = model.model
        self.layers = list(self.body.layers)
        self.norm = self.body.norm
        self.n_layers = len(self.layers)
        emb, head = model.get_input_embeddings(), model.get_output_embeddings()
        if getattr(head, "bias", None) is not None:
            raise NotImplementedError("LM heads with a bias are not supported")
        self.tied = head.weight is emb.weight
        model.eval()                                      # no dropout: a layer is recomputed in the backward
        model.requires_grad_(False)
        if hasattr(model, "config"):
            model.config.use_cache = False
        SO = self._so = _stream_offload()

        self._lnamed = [list(layer.named_parameters()) for layer in self.layers]    # per layer: [(name, Parameter)]
        for layer, named in zip(self.layers, self._lnamed):
            if any(True for _ in layer.buffers()):
                raise NotImplementedError("decoder layers with registered buffers are not supported")
            for _, p in named:
                if p.dtype != self.dtype:
                    p.data = p.data.to(self.dtype)

        # Frozen decoder layers: one exact-size pinned host buffer per layer and `stream_buffers` GPU slots,
        # owned by stream_offload.LayerStreamer. This engine runs the layers itself (ensure() before each use)
        # and takes a layer out of the streamer while it is the trainable block.
        n_res = min(cfg.resident_layers, self.n_layers)
        self.n_stream = self.n_layers - n_res
        self.streamer = None
        if self.n_stream:
            if cfg.stream_buffers < 1:
                raise ValueError("stream_buffers must be >= 1 when not every layer is resident")
            self.streamer = SO.LayerStreamer(self.layers[:self.n_stream], prefetch=cfg.stream_buffers - 1,
                                             device=self.device, keep=lambda name, p: False)
            for i in range(self.n_stream):
                self.streamer.adopt(i)                    # drops the loaded copy, layer by layer
            self.streamer.finalize(hooks=False)
        for layer in self.layers[self.n_stream:]:         # resident: the GPU tensor is the stored weight
            layer.to(self.device)
        self._hv: list = []                               # per layer: host views aligned with _lnamed, or None
        for l, named in enumerate(self._lnamed):
            if l >= self.n_stream:
                self._hv.append(None)
                continue
            by = {id(r.holder): v for r, v in zip(self.streamer.refs[l], self.streamer.host_views(l))}
            if any(id(p) not in by for _, p in named):
                raise NotImplementedError("decoder layers that share weights are not supported")
            self._hv.append([by[id(p)] for _, p in named])

        self._pinned: list = []                           # embedding / head host matrices registered with CUDA
        self._E_host = self._host_matrix(emb.weight)
        self._W_host = self._E_host if self.tied else self._host_matrix(head.weight)
        # low 16 bits of trained fp32 masters (master_bits=32); pages cost RAM only once they are written
        self._exact = self.dtype == torch.bfloat16 and cfg.master_bits == 32
        self._lo: dict = {}                               # (layer, param index) | "embed" | "head" -> int16 tensor
        self._norm_master = None                          # fp32 masters of the final norm
        for name, child in self.body.named_children():    # final norm, rotary tables: small, GPU-resident
            if child is not emb and name != "layers":
                child.to(device=self.device)
                for p in child.parameters():
                    p.data = p.data.to(self.dtype)

        # blocks and schedule
        dim = self._E_host.shape[1]
        rows = (self._E_host.shape[0], dim)
        self.blocks = build_blocks(
            [[(n, p.numel(), p.dim(), p.shape[0]) for n, p in named] for named in self._lnamed], cfg.granularity,
            norm_numel=sum(p.numel() for p in self.norm.parameters()),
            embed=rows if cfg.train_embeddings else None,
            head=(self._W_host.shape[0], dim) if cfg.train_embeddings and not self.tied else None,
            embed_chunks=cfg.embed_chunks, stripes=cfg.stripes)
        self.schedule = BlockSchedule(len(self.blocks), cfg.order, cfg.seed)

        self._side = torch.cuda.Stream(device=self.device)           # for the streamed LM head
        self._W_gpu = self._W_host.to(self.device) if cfg.head == "resident" else None
        self._head_buf = self._head_ev = None
        self._round_gen = torch.Generator(device=self.device).manual_seed(cfg.seed)

        self._bw: dict[int, list] = {}                    # layer -> trainable tensors used in that layer
        self._stripe: list = []                           # (layer, param index, row0, row1, master) of the stripe
        self._vec: list = []                              # (layer, param index) of 1-D tensors bound to a master
        self._linear: list = []                           # per layer: {param index: its nn.Linear}
        self.active_names: list = []                      # names of the trainable tensors, in optimizer order
        self._phase: str | None = None
        self._ckpt: dict[int, tuple] = {}
        self._ckpt_from = self.n_layers
        self._h_top = None
        self._hooks = []
        for l, layer in enumerate(self.layers):
            self._hooks.append(layer.register_forward_pre_hook(self._pre_hook(l), with_kwargs=True))
            self._hooks.append(layer.register_forward_hook(self._post_hook(l)))
        if cfg.granularity == "stripe":
            for l, layer in enumerate(self.layers):
                index = {id(p): i for i, (_, p) in enumerate(self._lnamed[l])}
                owner = {index[id(m.weight)]: m for m in layer.modules()
                         if isinstance(m, torch.nn.Linear) and id(m.weight) in index}
                missing = [n for i, (n, p) in enumerate(self._lnamed[l]) if p.dim() >= 2 and i not in owner]
                if missing:
                    raise NotImplementedError(f"stripe blocks need every weight matrix to be an nn.Linear: {missing}")
                for m in owner.values():
                    self._hooks.append(m.register_forward_hook(self._stripe_hook))
                self._linear.append(owner)

        self.global_step = 0
        self._block_step = 0
        self.stats = {"micro_batches": 0, "fwd_layers": 0, "bwd_layers": 0}    # layer executions so far
        self._active: int | None = None
        self._params: list = []
        self._opt = None
        self._rows = None                                 # fp32 master of the active embedding / head rows
        self._closed = False
        self._activate(self.schedule.current)

    # ---------------------------------------------------------------- construction helpers
    @classmethod
    def from_pretrained(cls, name_or_path: str, cfg: OffloadConfig | None = None, device="cuda", **kw):
        from transformers import AutoModelForCausalLM
        cfg = cfg or OffloadConfig()
        dtype = torch.bfloat16 if cfg.storage_dtype == "bfloat16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype, low_cpu_mem_usage=True, **kw)
        eng = cls(model, cfg, device)
        if pathlib.Path(str(name_or_path)).is_dir():
            eng.load_residual(name_or_path)
        return eng

    def _host_matrix(self, param):
        """The embedding / head matrix as an exact-size pinned host tensor (the parameter becomes it)."""
        t = torch.empty(param.shape, dtype=self.dtype)
        t.copy_(param.data)
        t, registered = self._so.pin_host(t)
        if registered:
            self._pinned.append(t)
        param.data = t
        return t

    def __del__(self) -> None:
        if getattr(self, "_pinned", None):
            self._so.unpin_host(self._pinned)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    @staticmethod
    def _stripe_hook(module, args, output):
        """Rows of the active stripe come from their fp32 master instead of the frozen (streamed) weight."""
        ov = module.__dict__.get("_offload_rows")
        if ov is not None:
            a, z, rows = ov
            output[..., a:z] = F.linear(args[0], rows, None if module.bias is None else module.bias[a:z])
        return output

    # ---------------------------------------------------------------- streaming
    def _prefetch_head(self) -> None:
        if self._W_gpu is not None or self._head_buf is not None:
            return
        # The allocator may hand out memory that tensors of this (default) stream used a moment ago and whose
        # kernels are still queued, which is safe only for work on the same stream. The copy runs on the side
        # stream, so it must not start before the default stream has reached this point.
        buf = torch.empty(self._W_host.shape, dtype=self.dtype, device=self.device)
        here = torch.cuda.Event()
        here.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._side):
            self._side.wait_event(here)
            buf.copy_(self._W_host, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self._side)
        self._head_buf, self._head_ev = buf, ev

    def _head_weight(self):
        if self._W_gpu is not None:
            return self._W_gpu
        self._prefetch_head()
        torch.cuda.current_stream(self.device).wait_event(self._head_ev)
        return self._head_buf

    def _pre_hook(self, l: int):
        def hook(module, args, kwargs):
            if self._phase != "fwd":
                return None
            if l < self.n_stream:
                self.streamer.ensure(l, +1)               # this layer's weights, and the next one starts copying
            if l == max(0, self.n_layers - 2) and self.cfg.head == "streamed":
                self._prefetch_head()                     # overlaps the last two layers
            if l >= self._ckpt_from:                      # activation checkpoint: the layer's input and call
                if args:
                    self._ckpt[l] = (args[0], args[1:], kwargs)
                else:
                    kw = dict(kwargs)
                    self._ckpt[l] = (kw.pop("hidden_states"), (), kw)
            return None
        return hook

    def _post_hook(self, l: int):
        def hook(module, args, output):
            if self._phase == "fwd" and l == self.n_layers - 1:
                self._h_top = output[0] if isinstance(output, tuple) else output
            return None
        return hook

    def stream_stats(self) -> dict:
        """Host-to-GPU traffic of the frozen layers so far: copies, bytes, and uses that needed no copy."""
        st = self.streamer.stats if self.streamer is not None else {"h2d_bytes": 0, "fetches": 0, "hits": 0}
        return {"copies": st["fetches"], "hits": st["hits"], "gb": round(st["h2d_bytes"] / 2**30, 1)}

    # ---------------------------------------------------------------- block activation and write-back
    @property
    def active_block(self) -> Block:
        return self.blocks[self._active]

    @property
    def block_step(self) -> int:
        """Optimizer steps taken on the active block so far (0 .. block_steps - 1)."""
        return self._block_step

    def _make_optimizer(self, params):
        c = self.cfg
        groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": c.weight_decay},
                  {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
        groups = [g for g in groups if g["params"]]
        if c.optimizer == "adamw8bit":
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, lr=c.lr, betas=c.betas, eps=c.eps)
        return torch.optim.AdamW(groups, lr=c.lr, betas=c.betas, eps=c.eps, fused=True)

    def _stored(self, l: int, i: int, rows: tuple | None = None):
        """Parameter i of layer l as stored (storage dtype, on the GPU): a fresh copy of the host weight for a
        streamed layer, the resident tensor itself otherwise. `rows` selects a row range."""
        src = self._hv[l][i] if self._hv[l] is not None else self._lnamed[l][i][1].data
        if rows is not None:
            src = src[rows[0]:rows[1]]
        return src.to(self.device)

    def _master(self, stored, lo):
        """The fp32 master of a stored weight and its host residual (if it has one); never an alias of it."""
        if lo is not None:
            return join_fp32(stored, lo.to(self.device))
        m = stored.float()
        return m.clone() if m.dtype == stored.dtype else m

    def _residual(self, key, shape, rows: tuple | None = None, create: bool = False):
        """The int16 residual of a tensor (or of some of its rows); None when there is none."""
        if key not in self._lo:
            if not (create and self._exact):
                return None
            import numpy as np                            # calloc: untouched pages take no RAM
            self._lo[key] = torch.from_numpy(np.zeros(tuple(shape), dtype=np.int16))
        lo = self._lo[key]
        return lo if rows is None else lo[rows[0]:rows[1]]

    def _to_storage(self, master, lo_view=None, dither: bool = True):
        """Master -> the stored value the frozen forward computes with (and its residual into `lo_view`)."""
        if self._exact:
            q, lo = split_fp32(master)
            if lo_view is not None:
                lo_view.copy_(lo)
            return q
        if self.dtype == torch.float32:
            return master
        if self.cfg.writeback == "stochastic" and dither:
            return stochastic_round_to_bf16(master, self._round_gen)
        return master.to(self.dtype)

    def _write(self, l: int, i: int, master, write: bool, rows: tuple | None = None) -> None:
        """Put a master (of the whole tensor or of some rows) back into parameter i of layer l."""
        p = self._lnamed[l][i][1]
        streamed = self._hv[l] is not None
        if not write:                                     # only right after activation: the stored value is intact
            if not streamed and rows is None:
                p.data = self._to_storage(master, dither=False)
            return
        q = self._to_storage(master, self._residual((l, i), p.shape, rows, create=True))
        if streamed:
            dst = self._hv[l][i]
            (dst if rows is None else dst[rows[0]:rows[1]]).copy_(q)
        elif rows is None:
            p.data = q
        else:
            p.data[rows[0]:rows[1]].copy_(q)

    def _activate(self, bi: int) -> None:
        blk = self.blocks[bi]
        params, names_out = [], []
        self._bw = {}
        if blk.kind == "layer":
            l, names = blk.layer, set(blk.params)
            if l < self.n_stream:
                self.streamer.detach(l)                   # this layer's weights now live in the tensors below
            for i, (n, p) in enumerate(self._lnamed[l]):
                g = self._stored(l, i)
                if n in names:                            # fp32 master; autocast casts it for the matmul
                    p.data = self._master(g, self._residual((l, i), p.shape))
                    p.requires_grad_(True)
                    params.append(p)
                    names_out.append(f"layers.{l}.{n}")
                else:
                    p.data = g
            self._bw[l] = list(params)
        elif blk.kind == "stripe":
            s, d = blk.rows
            for l in range(self.n_layers):
                mine = []
                for i, (n, p) in enumerate(self._lnamed[l]):
                    if p.dim() >= 2:                      # a slice of rows: a separate small master, see _stripe_hook
                        a, z = stripe_rows(p.shape[0], s, d)
                        if z <= a:
                            continue
                        m = torch.nn.Parameter(self._master(self._stored(l, i, (a, z)),
                                                            self._residual((l, i), p.shape, (a, z))))
                        self._linear[l][i]._offload_rows = (a, z, m)
                        self._stripe.append((l, i, a, z, m))
                        names_out.append(f"layers.{l}.{n}[{a}:{z}]")
                    else:                                 # norm scale / bias: whole tensor, kept on the GPU
                        m = p
                        p.data = self._master(self._stored(l, i), self._residual((l, i), p.shape))
                        p.requires_grad_(True)
                        self._vec.append((l, i))
                        names_out.append(f"layers.{l}.{n}")
                    mine.append(m)
                self._bw[l] = mine
                params += mine
        else:
            a, b = blk.rows
            src = self._E_host if blk.kind == "embed" else self._W_host
            self._rows = torch.nn.Parameter(self._master(src[a:b].to(self.device),
                                                         self._residual(blk.kind, src.shape, (a, b))))
            params.append(self._rows)
            names_out.append(blk.name)
        if blk.with_norm:
            for i, p in enumerate(self.norm.parameters()):
                p.data = self._norm_master[i].clone() if self._norm_master else p.data.float()
                p.requires_grad_(True)
                params.append(p)
                names_out.append(f"norm.{i}")
        self._active, self._params, self._block_step, self.active_names = bi, params, 0, names_out
        self._opt = self._make_optimizer(params)

    def _deactivate(self, write: bool = True) -> None:
        """Store the active block (see master_bits / writeback) and freeze it again. write=False drops it
        unchanged, which is only valid right after activation (before a saved state is restored)."""
        if self._active is None:
            return
        blk = self.active_block
        if blk.kind == "layer":
            l = blk.layer
            for i, (_, p) in enumerate(self._lnamed[l]):
                if p.requires_grad:
                    self._write(l, i, p.data, write)
                    p.requires_grad_(False)
                    p.grad = None
            if l < self.n_stream:
                self.streamer.attach(l)                   # tensors point at the slot again; the copy is refreshed
        elif blk.kind == "stripe":
            for l, i, a, z, m in self._stripe:
                self._linear[l][i].__dict__.pop("_offload_rows", None)
                self._write(l, i, m.data, write, (a, z))
            for l, i in self._vec:
                p = self._lnamed[l][i][1]
                self._write(l, i, p.data, write)
                p.requires_grad_(False)
                p.grad = None
            self._stripe, self._vec = [], []
            for l in range(self.n_stream):
                self.streamer.bind(l, "slot")             # the 1-D tensors point at their slot again
            if write and self.streamer is not None:
                self.streamer.invalidate()                # every layer's host copy changed
        elif write:
            a, b = blk.rows
            host = self._E_host if blk.kind == "embed" else self._W_host
            q = self._to_storage(self._rows.data, self._residual(blk.kind, host.shape, (a, b), create=True))
            host[a:b].copy_(q)
            if self._W_gpu is not None and (blk.kind == "head" or self.tied):
                self._W_gpu[a:b].copy_(q)
        if blk.with_norm:                                 # the norm lives on the GPU: no host copy to write
            if write and self._exact:
                self._norm_master = [p.data.clone() for p in self.norm.parameters()]
            for p in self.norm.parameters():
                p.requires_grad_(False)
                p.grad = None
                p.data = self._to_storage(p.data, dither=write)
        self._rows, self._params, self._opt, self._active, self._bw = None, [], None, None, {}

    def switch_block(self, block: int | None = None) -> Block:
        """Store the active block and activate the next one in the schedule (or a given block index)."""
        self._deactivate()
        self._activate(self.schedule.advance() if block is None else block)
        return self.active_block

    # ---------------------------------------------------------------- one micro-batch
    def _to_dev(self, t):
        """Small host tensor -> GPU without waiting for the kernels already queued (pinned + non_blocking)."""
        return t.pin_memory().to(self.device, non_blocking=True)

    def _embed(self, ids_cpu):
        """Input embeddings looked up in host RAM. Rows of an active embedding block come from its master."""
        b, t = ids_cpu.shape
        flat = ids_cpu.reshape(-1)
        x = self._to_dev(self._E_host.index_select(0, flat))
        blk = self.active_block
        if blk.kind == "embed":
            a, z = blk.rows
            hit = ((flat >= a) & (flat < z)).nonzero().squeeze(1)       # on the CPU: no device sync
            if hit.numel():
                vals = self._rows.index_select(0, self._to_dev(flat[hit] - a)).to(x.dtype)
                x = x.index_copy(0, self._to_dev(hit), vals)
        return x.view(b, t, -1)

    @staticmethod
    def _acc(p, g) -> None:
        g = g.to(p.dtype)
        if p.grad is None:
            p.grad = g
        else:
            p.grad.add_(g)

    def _top(self, h_top, sel, tgt, n: int, scale: float, need_dh: bool, grad: bool):
        """Final norm + LM head + cross-entropy on the selected positions, `ce_chunk` at a time.

        Returns (sum of CE * scale / n as a detached 0-d tensor, dL/dh_top or None).
        """
        blk = self.active_block
        norm_params = [p for p in self.norm.parameters() if p.requires_grad] if grad else []
        rows = self._rows if blk.kind == "head" or (blk.kind == "embed" and self.tied) else None
        w = self._head_weight()
        h = h_top.detach().requires_grad_(need_dh)
        with torch.set_grad_enabled(grad), self._autocast():
            hs = self.norm(h).reshape(-1, h.shape[-1]).index_select(0, sel)
        back = hs.requires_grad                           # the final norm or something below it needs dL/dhs
        hs_d = hs.detach()
        g_hs = torch.empty_like(hs_d) if back else None
        rb = rows.detach().to(w.dtype).requires_grad_(grad) if rows is not None else None
        a, z = blk.rows
        denom = scale / max(1, n)
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        for i in range(0, n, self.cfg.ce_chunk):
            hc = hs_d[i:i + self.cfg.ce_chunk].requires_grad_(back)
            with torch.set_grad_enabled(grad), self._autocast():
                logits = F.linear(hc, w)
                if rb is not None:                        # the active rows of the head come from the master
                    logits[:, a:z] = F.linear(hc, rb)
                loss = F.cross_entropy(logits.float(), tgt[i:i + self.cfg.ce_chunk], reduction="sum") * denom
            inputs = ([hc] if back else []) + ([rb] if rb is not None and grad else [])
            if inputs:
                gs = torch.autograd.grad(loss, inputs)
                if back:
                    g_hs[i:i + self.cfg.ce_chunk] = gs[0]
                if rb is not None:
                    self._acc(rows, gs[-1])
            total += loss.detach()
        g = None
        if back and n > 0:
            inputs = ([h] if need_dh else []) + norm_params
            gs = torch.autograd.grad(hs, inputs, grad_outputs=g_hs)
            if need_dh:
                g = gs[0]
            for p, gp in zip(norm_params, gs[1:] if need_dh else gs):
                self._acc(p, gp)
        if self._W_gpu is None:
            self._head_buf = self._head_ev = None         # streamed head: off the GPU again
        return total, g

    def _run(self, input_ids, labels, attention_mask, scale: float, grad: bool):
        if self._closed:
            raise RuntimeError("engine is closed")
        dev = self.device
        ids = input_ids.detach().to("cpu")
        lab = labels.detach().to("cpu")
        b, t = ids.shape
        mask = lab[:, 1:] != -100
        pos = mask.nonzero()
        n = int(pos.shape[0])
        sel = self._to_dev(pos[:, 0] * t + pos[:, 1])     # hidden-state rows whose next token is a target
        tgt = self._to_dev(lab[:, 1:][mask])
        att = None
        if attention_mask is not None:
            att = attention_mask.to(dev) if attention_mask.is_cuda else self._to_dev(attention_mask)
        blk = self.active_block
        top_layer = self.n_layers

        x0 = self._embed(ids)
        from_embed = grad and x0.requires_grad            # an active embedding row is in this batch
        if not grad:
            stop = top_layer                              # forward only
        elif not self.cfg.early_stop or from_embed:
            stop = 0
        elif blk.kind in ("layer", "stripe"):
            stop = blk.layer                              # a stripe touches every layer: all the way down
        else:
            stop = top_layer                              # head rows (or embedding rows not in the batch)
        dx_at_stop = grad and (from_embed or not self.cfg.early_stop)

        self._ckpt, self._ckpt_from, self._h_top, self._phase = {}, stop, None, "fwd"
        try:
            with torch.no_grad(), self._autocast():
                self.body(inputs_embeds=x0.detach(), attention_mask=att, use_cache=False)
            self._phase = "bwd"
            h_top, self._h_top = self._h_top, None
            total, g = self._top(h_top, sel, tgt, n, scale, need_dh=stop < top_layer and n > 0, grad=grad)
            del h_top
            if g is not None:
                for l in range(top_layer - 1, stop - 1, -1):
                    x, args, kw = self._ckpt.pop(l)
                    need_dx = l > stop or dx_at_stop
                    params = self._bw.get(l, [])
                    if l < self.n_stream:                 # weights back in their slot; the layer below starts copying
                        self.streamer.ensure(l, -1, stop)
                    x = x.detach().requires_grad_(need_dx)
                    with torch.enable_grad(), self._autocast():
                        y = self.layers[l](x, *args, **kw)
                        y = y[0] if isinstance(y, tuple) else y
                    gs = torch.autograd.grad(y, ([x] if need_dx else []) + params, grad_outputs=g)
                    if need_dx:
                        g = gs[0]
                    for p, gp in zip(params, gs[1:] if need_dx else gs):
                        self._acc(p, gp)
                    del x, y, gs
                    self.stats["bwd_layers"] += 1
                if from_embed:
                    self._acc(self._rows, torch.autograd.grad(x0, [self._rows], grad_outputs=g)[0])
        finally:
            self._phase, self._ckpt, self._h_top = None, {}, None
        self.stats["micro_batches"] += 1
        self.stats["fwd_layers"] += self.n_layers
        if self.streamer is not None:                     # start on the next forward's first streamed layer
            self.streamer.prefetch_layer(next((i for i in range(self.n_stream) if i not in self.streamer.detached), -1))
        return total, n

    def forward_backward(self, input_ids, labels, attention_mask=None, scale: float = 1.0):
        """One micro-batch: accumulate d(scale * mean CE)/d(active block) into the active parameters' .grad.

        input_ids / labels: (B, T) LongTensors (CPU preferred); labels are -100 where no loss is taken and the
        loss at position t is for predicting labels[t] from the tokens before it. Returns (loss, n) with loss a
        detached 0-d GPU tensor (scale * mean CE over the n target positions); nothing here waits on the GPU.
        """
        return self._run(input_ids, labels, attention_mask, scale, grad=True)

    def loss(self, input_ids, labels, attention_mask=None):
        """Mean CE of one batch with the current weights, forward only (streams the weights the same way)."""
        return self._run(input_ids, labels, attention_mask, 1.0, grad=False)

    def step(self, lr: float | None = None) -> None:
        """AdamW step on the active block from the accumulated gradients; switch block after K steps."""
        if lr is not None:
            for g in self._opt.param_groups:
                g["lr"] = lr
        if self.cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_([p for p in self._params if p.grad is not None], self.cfg.max_grad_norm)
        self._opt.step()
        self._opt.zero_grad(set_to_none=True)
        self.global_step += 1
        self._block_step += 1
        if self._block_step >= self.cfg.block_steps:
            self.switch_block()

    # ---------------------------------------------------------------- state
    def state_dict(self) -> dict:
        """Trainer state: schedule position, the active block's fp32 master and its optimizer state.

        The frozen weights are the model itself (save_pretrained); a resume needs both.
        """
        def cpu(o):
            if isinstance(o, torch.Tensor):
                return o.detach().to("cpu", copy=True)
            if isinstance(o, dict):
                return {k: cpu(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return type(o)(cpu(v) for v in o)
            return copy.deepcopy(o)
        return {"version": STATE_VERSION, "global_step": self.global_step, "block_step": self._block_step,
                "active": self._active, "block_name": self.active_block.name, "n_blocks": len(self.blocks),
                "schedule": self.schedule.state_dict(), "masters": [cpu(p) for p in self._params],
                "optimizer": cpu(self._opt.state_dict()), "round_rng": cpu(self._round_gen.get_state()),
                "config": dataclasses.asdict(self.cfg)}

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("version") != STATE_VERSION:
            raise ValueError(f"unsupported state version {sd.get('version')}")
        if sd["n_blocks"] != len(self.blocks) or self.blocks[sd["active"]].name != sd["block_name"]:
            raise ValueError("state was saved with a different model or block partition")
        self._deactivate(write=False)
        self.schedule.load_state_dict(sd["schedule"])
        self._restore(sd)

    def _restore(self, sd: dict) -> None:
        self._activate(sd["active"])
        for p, m in zip(self._params, sd["masters"]):
            p.data.copy_(m)
        self._opt.load_state_dict(sd["optimizer"])
        self._round_gen.set_state(sd["round_rng"])
        self.global_step, self._block_step = sd["global_step"], sd["block_step"]

    RESIDUAL_FILE = "offload_residual.safetensors"

    def _bind_streamed(self, where: str) -> None:
        for i in range(self.n_stream):
            self.streamer.bind(i, where)

    def save_pretrained(self, path, **kw) -> None:
        """Write the whole model as an ordinary HF checkpoint (storage dtype); training can continue.

        With master_bits=32 the low bits of the trained masters go to RESIDUAL_FILE next to it; from_pretrained
        on that directory picks them up, so a resumed run continues from the exact fp32 masters.
        """
        sd = self.state_dict()
        self._deactivate()
        try:
            self._bind_streamed("host")                   # the streamed layers' tensors: their host copy
            self.model.save_pretrained(path, **kw)
            res = {"lo." + (k if isinstance(k, str) else f"{k[0]}.{k[1]}"): v for k, v in self._lo.items()}
            res.update({f"norm.{i}": t.cpu() for i, t in enumerate(self._norm_master or [])})
            if res:
                from safetensors.torch import save_file
                save_file(res, str(pathlib.Path(path) / self.RESIDUAL_FILE))
        finally:
            self._bind_streamed("slot")
            self._restore(sd)

    def load_residual(self, path) -> bool:
        """Load the fp32 residuals written by save_pretrained (no-op unless master_bits=32 and the file exists)."""
        f = pathlib.Path(path) / self.RESIDUAL_FILE
        if not self._exact or not f.exists():
            return False
        from safetensors.torch import load_file
        res = load_file(str(f))
        active = self._active
        self._deactivate(write=False)
        self._lo = {}
        for k, v in res.items():
            if k.startswith("lo."):
                key = k[3:].split(".")
                self._lo[(int(key[0]), int(key[1])) if len(key) == 2 else key[0]] = v
        norm = [res[f"norm.{i}"].to(self.device) for i in range(sum(1 for k in res if k.startswith("norm.")))]
        self._norm_master = norm or None
        self._activate(active)
        return True

    def close(self):
        """Store the active block, free every GPU buffer and return the model (on the CPU, storage dtype)."""
        if self._closed:
            return self.model
        self._deactivate()
        for h in self._hooks:
            h.remove()
        if self.streamer is not None:
            self.streamer.release_to_host()               # tensors become views of their (now unpinned) host copy
        for layer in self.layers[self.n_stream:]:
            layer.to("cpu")
        self._W_gpu = self._head_buf = self._head_ev = None
        for name, child in self.body.named_children():
            if name != "layers":
                child.to("cpu")
        torch.cuda.synchronize(self.device)               # no copy may still be reading a buffer that gets unpinned
        self._so.unpin_host(self._pinned)
        self._closed = True
        return self.model

    def memory_report(self) -> dict:
        """Bytes this engine keeps on the GPU between steps, and in host RAM."""
        es = torch.empty((), dtype=self.dtype).element_size()
        blk = self.active_block
        state_b = 2 if self.cfg.optimizer == "adamw8bit" else 8
        layer_b = [sum(p.numel() for _, p in named) * es for named in self._lnamed]
        st = self.streamer
        return {"active_block": blk.name, "active_params": blk.numel,
                "active_master_grad_opt_bytes": blk.numel * (4 + 4 + state_b),
                "stream_slot_bytes": sum(s.numel() for s in st.slots) if st is not None else 0,
                "resident_layer_bytes": sum(layer_b[self.n_stream:]),
                "head_bytes": self._W_host.numel() * es, "head": self.cfg.head,
                "host_bytes": (sum(st.layer_bytes) if st is not None else 0)
                + (1 if self.tied else 2) * self._E_host.numel() * es,
                "host_pinned_exact": st.summary()["host_pinned_exact"] if st is not None else True,
                "host_residual_bytes": sum(v.numel() * 2 for v in self._lo.values()),
                "layer_bytes": max(layer_b), "n_blocks": len(self.blocks)}


# --------------------------------------------------------------------------------------------------------
# Small CLI: fine-tune on a chat-format jsonl ({"messages": [..., {"role": "assistant", ...}]})
# --------------------------------------------------------------------------------------------------------
def _refuse_eval_only(path: pathlib.Path) -> None:
    for d in [path if path.is_dir() else path.parent, *path.resolve().parents]:
        if (d / ".EVAL_ONLY").exists():
            raise SystemExit(f"{path} is under {d}, which is marked .EVAL_ONLY: not training on it")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="HF model id or local dir (Llama / Qwen2 / Qwen3 family)")
    ap.add_argument("--train-file", type=pathlib.Path, required=True, help="chat-format jsonl; the last message is learnt")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=2048, help="padded tokens per micro-batch")
    ap.add_argument("--max-bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--steps", type=int, default=0, help="optimizer steps (0 = --epochs)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=0, help="linear LR warm-up steps at the start of every block")
    ap.add_argument("--save-every", type=int, default=0, help="checkpoint every N optimizer steps (0 = only at the end)")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/checkpoint (model + trainer_state.pt)")
    ap.add_argument("--log-every", type=int, default=10)
    for f in dataclasses.fields(OffloadConfig):
        if f.name in ("betas", "eps", "early_stop"):
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            ap.add_argument(flag, action="store_true", default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    a = ap.parse_args(argv)
    _refuse_eval_only(a.train_file)

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import train_s2
    from transformers import AutoTokenizer
    cfg = OffloadConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(OffloadConfig) if hasattr(a, f.name)})
    ckpt = a.out / "checkpoint"
    resume = a.resume and (ckpt / "trainer_state.pt").exists()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows = [r for r in (train_s2.encode(tok, json.loads(ln)["messages"], a.max_len)
                        for ln in a.train_file.read_text(encoding="utf-8").splitlines() if ln.strip()) if r]
    if not rows:
        raise SystemExit("no usable rows (every row longer than --max-len?)")
    eng = OffloadFT.from_pretrained(str(ckpt) if resume else a.base, cfg)
    if resume:
        eng.load_state_dict(torch.load(ckpt / "trainer_state.pt", weights_only=False))
    print(json.dumps({"rows": len(rows), **eng.memory_report()}), flush=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    per_epoch = math.ceil(len(train_s2.make_batches(rows, a.max_tokens, a.max_bs, None)) / a.accum)
    total = a.steps or max(1, int(per_epoch * a.epochs))

    def save() -> None:
        eng.save_pretrained(ckpt)
        torch.save(eng.state_dict(), ckpt / "trainer_state.pt")

    def micro_batches():
        epoch = 0
        while True:                                   # the same seed gives the same order, so a resume can skip
            for ids in train_s2.make_batches(rows, a.max_tokens, a.max_bs, random.Random(cfg.seed + epoch)):
                yield ids
            epoch += 1

    cpu = torch.device("cpu")
    it = micro_batches()
    for _ in range(eng.global_step * a.accum):
        next(it)
    a.out.mkdir(parents=True, exist_ok=True)
    acc, since, tokens, t0 = torch.zeros((), device=eng.device), 0, 0, time.perf_counter()
    while eng.global_step < total:
        for _ in range(a.accum):
            x, y, att, _, n_real = train_s2.collate(rows, next(it), pad, cpu)
            loss, _ = eng.forward_backward(x, y, att, scale=1.0 / a.accum)
            acc += loss
            tokens += n_real
        ramp = min(1.0, (eng.block_step + 1) / max(1, a.warmup))
        eng.step(lr=cfg.lr * ramp)
        since += 1
        if eng.global_step % a.log_every == 0 or eng.global_step == total:
            dt = time.perf_counter() - t0                 # float(acc) is the only read-back from the GPU
            print(json.dumps({"step": eng.global_step, "loss": round(float(acc) / since, 4),
                              "block": eng.active_block.name, "tok_s": round(tokens / dt),
                              "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}), flush=True)
            acc.zero_()
            since, tokens, t0 = 0, 0, time.perf_counter()
        if a.save_every and eng.global_step % a.save_every == 0:
            save()
    save()
    tok.save_pretrained(ckpt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
