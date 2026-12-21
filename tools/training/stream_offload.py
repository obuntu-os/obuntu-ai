#!/usr/bin/env python3
"""Stream frozen decoder-layer weights from pinned host RAM to the GPU, one layer ahead of use.

This lets (Q)LoRA train a base model whose frozen weights do not fit in VRAM. Only `prefetch + 1` layers'
worth of frozen weights are on the GPU at any time. The trainable parameters (LoRA A/B), embeddings, final
norm and lm_head stay resident.

    from stream_offload import find_decoder_layers, quantize_nf4_, stream_layers
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)          # on the CPU
    layers = find_decoder_layers(model)
    streamer = stream_layers(model, layers, prefetch=1, prepare=lambda l: quantize_nf4_(l, "cuda"))
    model = get_peft_model(model, lora_cfg)        # LoRA weights land on the GPU, next to the base layers
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

Design (docs/models/systems-roadmap.md B.3, D14):
- Host side. Each layer's frozen tensors are packed into one page-locked host buffer per layer. These are
  nn.Parameter data (bf16, or bitsandbytes NF4 `Params4bit` bytes) and, for NF4, the QuantState tensors
  (absmax, code, offset, nested state2). The buffer is pinned with cudaHostRegister at its exact size; the
  caching pinned allocator would round it up to a power of two. One H2D memcpy then moves a whole layer.
- Device side. There are `prefetch + 1` GPU slot buffers, allocated once. Layer i always lives in slot
  i % (prefetch + 1). Every streamed tensor is a permanent view into its slot, so module code, autograd
  saved tensors and bitsandbytes' `ctx.tensors` / `ctx.state` (stored as Python attributes, outside
  saved-tensor hooks) all keep pointing at valid memory. A slot only needs the right *contents* at the
  moment a kernel reads it. Nothing is allocated or freed per step: the slots are the reusable pool.
- Forward. A forward pre-hook on layer i makes the compute stream wait for slot(i)'s copy. It then issues
  the copies for layers i+1..i+prefetch on a dedicated side stream. Before overwriting a slot, the side
  stream waits on an event recorded on the compute stream, so the old occupant's queued kernels finish first.
- Backward. A forward post-hook registers a hook on the layer's output tensor. It fires as soon as
  backward reaches layer i: before any of layer i's backward kernels and before non-reentrant
  checkpointing recomputes the layer. It then re-fetches layer i if it was evicted and prefetches i-1..
  i-prefetch. transformers 5.x checkpoints `forward`, not `__call__`, so module hooks do not re-run during
  recompute; the output hook covers every case. Without checkpointing the same hook makes the weights saved
  by the forward pass valid again for backward.
- A layer already in its slot is not copied again. The last `prefetch + 1` layers of the forward pass are
  reused by backward, and the first ones by the next step's forward.

Limits: one CUDA device and one compute stream. Run backward() once per forward pass. Backward through
an older forward graph (two training forwards summed into one backward) raises instead of reading evicted
weights. Base weights must stay frozen and unmerged while streamed. `state_dict()` of a streamed layer
reads whatever is in its slot, so call `remove()` first to materialise the weights. Not tested with
torch.compile.

Driving the streamer yourself (offload_ft.py, which runs its own layer-by-layer backward and trains the
weights block by block): `LayerStreamer(...)`, `adopt(i)` for every layer, `finalize(hooks=False)`, then
`ensure(i, direction)` before each use of layer i. `detach(i)` / `attach(i)` take a layer out of streaming
while its weights live elsewhere, `host_views(i)` are writable CPU views of the host copy (call
`invalidate(i)` after writing), and `bind(i, "host" | "slot")` / `release_to_host()` point the tensors at
the host copy, e.g. to save a checkpoint.
"""
from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn

ALIGN = 512          # byte alignment of each tensor inside a slot (CUDA kernels need >= 16)


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _storage_key(t: torch.Tensor) -> tuple[str, int]:
    return (str(t.device), t.untyped_storage().data_ptr())


def _quant_state_slots(qs: Any) -> list[tuple[Any, str]]:
    """(holder, attribute) pairs of every tensor in a bitsandbytes QuantState (nested state2 included)."""
    out = []
    for attr in ("absmax", "code", "offset"):
        if isinstance(getattr(qs, attr, None), torch.Tensor):
            out.append((qs, attr))
    st2 = getattr(qs, "state2", None)
    if st2 is not None:
        out += _quant_state_slots(st2)
    return out


class _Ref:
    """One streamed tensor: how to read it and how to rebind it."""

    __slots__ = ("holder", "attr", "is_param", "dtype", "shape", "offset", "nbytes")

    def __init__(self, holder: Any, attr: str | None, t: torch.Tensor):
        self.holder, self.attr = holder, attr
        self.is_param = attr is None             # holder is the nn.Parameter itself
        self.dtype, self.shape = t.dtype, tuple(t.shape)
        self.offset = 0
        self.nbytes = _nbytes(t)

    def get(self) -> torch.Tensor:
        return self.holder.data if self.is_param else getattr(self.holder, self.attr)

    def set(self, t: torch.Tensor) -> None:
        if self.is_param:
            self.holder.data = t
        else:
            setattr(self.holder, self.attr, t)


Keep = Callable[[str, nn.Parameter], bool]


def default_keep(respect_requires_grad: bool) -> Keep:
    """Parameters that stay resident: PEFT adapters ('lora_' in the name) and, once trainability has been set up
    (some parameter already frozen), anything still requiring grad."""
    return lambda name, p: "lora_" in name or (respect_requires_grad and p.requires_grad)


def _layer_refs(layer: nn.Module, keep: Keep) -> list[_Ref]:
    """Base parameters of a layer and, for NF4 Params4bit, their quantisation state tensors."""
    refs, seen = [], set()
    for mname, mod in layer.named_modules():
        for pname, p in mod._parameters.items():
            if p is None or id(p) in seen or keep(f"{mname}.{pname}" if mname else pname, p):
                continue
            seen.add(id(p))
            if type(p).__name__ == "Params4bit" and not getattr(p, "bnb_quantized", True):
                raise ValueError("stream_layers: a Params4bit is not quantised yet; quantise the layer first "
                                 "(e.g. prepare=lambda l: quantize_nf4_(l, 'cuda'))")
            refs.append(_Ref(p, None, p.data))
            qs = getattr(p, "quant_state", None)
            if qs is not None:
                for holder, attr in _quant_state_slots(qs):
                    if (id(holder), attr) not in seen:
                        seen.add((id(holder), attr))
                        refs.append(_Ref(holder, attr, getattr(holder, attr)))
    return refs


def _view(storage: torch.UntypedStorage, device: torch.device, ref: _Ref) -> torch.Tensor:
    """A fresh tensor over storage[offset:offset+nbytes] with its own version counter."""
    esize = torch.empty(0, dtype=ref.dtype).element_size()
    shape = ref.shape
    stride = torch.empty(shape, dtype=ref.dtype, device="meta").stride()
    return torch.empty(0, dtype=ref.dtype, device=device).set_(storage, ref.offset // esize, shape, stride)


def _pin(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Page-lock a CPU tensor in place at its exact size; fall back to a pinned copy."""
    try:
        rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), _nbytes(t), 0)
        if int(rc) == 0:
            return t, True
    except (RuntimeError, AttributeError):
        pass
    return t.pin_memory(), False


def pin_host(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Page-lock a CPU tensor for asynchronous copies. Returns (tensor, registered): registered=True means `t`
    itself was locked in place at its exact size (undo with unpin_host); otherwise a pinned copy is returned."""
    return _pin(t)


def unpin_host(tensors: list[torch.Tensor]) -> None:
    """Undo pin_host's in-place registration for every tensor in the list, and empty the list."""
    for t in tensors:
        try:
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
        except Exception:   # noqa: BLE001 - best effort (also runs at interpreter shutdown)
            pass
    tensors.clear()


def _first_grad_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out if out.requires_grad else None
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (tuple, list)):
        for o in out:
            t = _first_grad_tensor(o)
            if t is not None:
                return t
    return None


class LayerStreamer:
    """Owns the host copies, the GPU slots and the hooks for a list of layers run in order."""

    def __init__(self, layers: list[nn.Module], prefetch: int = 1, device: torch.device | str | None = None,
                 keep: Keep | None = None):
        if prefetch < 0:
            raise ValueError("prefetch must be >= 0")
        self.device = torch.device(device or f"cuda:{torch.cuda.current_device()}")
        if self.device.type != "cuda":
            raise ValueError("stream_layers needs a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.layers = list(layers)
        self.keep = keep or default_keep(False)
        self.prefetch = min(prefetch, max(0, len(self.layers) - 1))
        self.n_slots = self.prefetch + 1
        self.refs: list[list[_Ref]] = [[] for _ in self.layers]
        self.host: list[torch.Tensor | None] = [None] * len(self.layers)
        self.layer_bytes = [0] * len(self.layers)
        self._registered: list[torch.Tensor] = []       # host buffers pinned with cudaHostRegister
        self.slots: list[torch.Tensor] = []
        self.owner = [-1] * self.n_slots
        self.side = torch.cuda.Stream(self.device)
        self.load_evt = [torch.cuda.Event() for _ in range(self.n_slots)]
        self.free_evt = [torch.cuda.Event() for _ in range(self.n_slots)]
        self.used_on: list[torch.cuda.Stream | None] = [None] * self.n_slots
        self.handles: list[Any] = []
        self.epoch = 0
        self.stats = {"h2d_bytes": 0, "fetches": 0, "hits": 0}
        self.detached: set[int] = set()                 # layers whose weights currently live outside the slots
        self.finalized = False

    # ---- setup ---------------------------------------------------------------------------------------
    def adopt(self, i: int, resident: set[tuple[str, int]] = frozenset()) -> None:
        """Copy layer i's frozen tensors into one pinned host buffer; point them at it (CPU) until finalize()."""
        refs = [r for r in _layer_refs(self.layers[i], self.keep) if _storage_key(r.get()) not in resident]
        off = 0
        for r in refs:
            r.offset = off
            off += _align(r.nbytes)
        host = torch.empty(max(off, ALIGN), dtype=torch.uint8)
        for r in refs:
            src = r.get().detach().contiguous().reshape(-1).view(torch.uint8)
            host[r.offset:r.offset + r.nbytes].copy_(src)
        host, registered = _pin(host)
        if registered:
            self._registered.append(host)
        for r in refs:          # interim: a correct-shape CPU view, so the GPU original can be freed now
            r.set(_view(host.untyped_storage(), torch.device("cpu"), r))
            if r.is_param:
                r.holder.requires_grad_(False)         # streamed weights are frozen by construction
        self.refs[i], self.host[i], self.layer_bytes[i] = refs, host, off
        # everything this layer still owns that is not streamed (LoRA weights, buffers, shared tensors) lives on the GPU
        for mod in self.layers[i].modules():
            for p in mod._parameters.values():
                if p is not None and p.device != self.device and not any(p is r.holder for r in refs):
                    p.data = p.data.to(self.device)
            for name, b in mod._buffers.items():
                if b is not None and b.device != self.device:
                    mod._buffers[name] = b.to(self.device)

    def finalize(self, hooks: bool = True) -> None:
        """Allocate the GPU slots, bind every streamed tensor to its slot view and install the hooks.

        hooks=False: no module hooks; the caller runs the layers itself and calls ensure() before each use.
        """
        for k in range(self.n_slots):
            size = max([self.layer_bytes[i] for i in range(k, len(self.layers), self.n_slots)] + [ALIGN])
            self.slots.append(torch.empty(size, dtype=torch.uint8, device=self.device))
        for i in range(len(self.layers)):
            self.bind(i, "slot")
        if hooks:
            for i, layer in enumerate(self.layers):
                self.handles.append(layer.register_forward_pre_hook(functools.partial(self._pre_forward, i)))
                self.handles.append(layer.register_forward_hook(functools.partial(self._post_forward, i)))
        self.finalized = True

    # ---- for callers that drive the layers themselves ------------------------------------------------
    def ensure(self, i: int, direction: int = 1, limit: int | None = None) -> None:
        """Layer i's weights are in its slot for everything queued on the current stream from now on, and its
        neighbours in `direction` (+1 forward, -1 backward) start copying, not going past layer `limit`."""
        stream = torch.cuda.current_stream(self.device)
        self._ensure(i, stream)
        self._prefetch(i, direction, stream, limit)

    def prefetch_layer(self, j: int) -> None:
        """Start copying layer j now (e.g. the first layer of the next forward pass)."""
        if 0 <= j < len(self.layers):
            self._fetch(j, torch.cuda.current_stream(self.device))

    def host_views(self, i: int) -> list[torch.Tensor]:
        """Typed CPU views of layer i's host copy, one per streamed tensor in `refs[i]` order. Writing to them
        changes what later fetches copy; call invalidate(i) afterwards."""
        st = self.host[i].untyped_storage()
        return [_view(st, torch.device("cpu"), r) for r in self.refs[i]]

    def bind(self, i: int, where: str = "slot") -> None:
        """Point layer i's streamed tensors at its GPU slot ("slot") or at the host copy on the CPU ("host")."""
        if where == "host":
            for r, v in zip(self.refs[i], self.host_views(i)):
                r.set(v)
        else:
            st = self.slots[i % self.n_slots].untyped_storage()
            for r in self.refs[i]:
                r.set(_view(st, self.device, r))

    def invalidate(self, i: int | None = None) -> None:
        """Forget that layer i (default: every layer) is in its slot, so its next use copies it again."""
        for k in range(self.n_slots):
            if i is None or self.owner[k] == i:
                self.owner[k] = -1

    def detach(self, i: int) -> None:
        """Stop streaming layer i: it is neither fetched nor waited for. The caller points the layer's tensors
        at weights of its own (e.g. trainable copies on the GPU) and calls attach(i) to give them back."""
        self.detached.add(i)

    def attach(self, i: int) -> None:
        """Stream layer i again from its (possibly rewritten) host copy."""
        self.detached.discard(i)
        self.bind(i, "slot")
        self.invalidate(i)

    def release_to_host(self) -> None:
        """Undo streaming without copying: every streamed tensor becomes a CPU view of its host buffer, which
        stays alive as that tensor's storage. Frees the slots and unpins the host memory."""
        torch.cuda.synchronize(self.device)
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for i in range(len(self.layers)):
            self.bind(i, "host")
        self.slots.clear()
        self.owner = [-1] * self.n_slots
        unpin_host(self._registered)
        self.finalized = False

    # ---- data movement -------------------------------------------------------------------------------
    def _fetch(self, j: int, stream: torch.cuda.Stream) -> None:
        """Start the H2D copy of layer j into its slot on the side stream (no-op if it is already there)."""
        if j in self.detached:
            return
        k = j % self.n_slots
        if self.owner[k] == j:
            self.stats["hits"] += 1
            return
        # the previous occupant may still be read by kernels already queued; let them finish before overwriting
        self.free_evt[k].record(self.used_on[k] or stream)
        self.side.wait_event(self.free_evt[k])
        with torch.cuda.stream(self.side):
            nb = self.layer_bytes[j]
            self.slots[k][:nb].copy_(self.host[j], non_blocking=True)
            self.load_evt[k].record(self.side)
        self.owner[k] = j
        self.used_on[k] = None
        self.stats["fetches"] += 1
        self.stats["h2d_bytes"] += self.layer_bytes[j]

    def _ensure(self, i: int, stream: torch.cuda.Stream) -> None:
        """Layer i is in its slot before anything queued on `stream` after this call."""
        if i in self.detached:
            return
        self._fetch(i, stream)
        k = i % self.n_slots
        stream.wait_event(self.load_evt[k])
        self.used_on[k] = stream

    def _prefetch(self, i: int, direction: int, stream: torch.cuda.Stream, limit: int | None = None) -> None:
        """Start copying the next `prefetch` streamed layers after i in `direction`. Detached layers are
        skipped, which can make the next layer share layer i's slot: that one is left to its own ensure(),
        because layer i's kernels are not queued yet and the copy would overtake them."""
        j, n = i, 0
        while n < self.prefetch:
            j += direction
            if not 0 <= j < len(self.layers) or (limit is not None and (j - limit) * direction > 0):
                return
            if j in self.detached:
                continue
            if j % self.n_slots == i % self.n_slots and i not in self.detached:
                return
            self._fetch(j, stream)
            n += 1

    # ---- hooks ---------------------------------------------------------------------------------------
    @staticmethod
    def _in_backward() -> bool:
        return torch._C._current_graph_task_id() != -1

    def _pre_forward(self, i: int, module: nn.Module, args: Any) -> None:
        stream = torch.cuda.current_stream(self.device)
        bwd = self._in_backward()                      # e.g. reentrant checkpointing replaying the layer
        if i == 0 and not bwd and torch.is_grad_enabled():
            self.epoch += 1
        self._ensure(i, stream)
        self._prefetch(i, -1 if bwd else 1, stream)

    def _post_forward(self, i: int, module: nn.Module, args: Any, output: Any) -> None:
        if self._in_backward() or not torch.is_grad_enabled():
            return
        t = _first_grad_tensor(output)
        if t is not None:
            t.register_hook(functools.partial(self._on_backward, i, self.epoch))

    def _on_backward(self, i: int, epoch: int, grad: torch.Tensor) -> None:
        if epoch != self.epoch:
            raise RuntimeError("stream_layers: backward through an older forward pass; its streamed weights may "
                               "have been evicted. Call backward() after each training forward.")
        stream = torch.cuda.current_stream(self.device)
        self._ensure(i, stream)
        self._prefetch(i, -1, stream)

    # ---- teardown / reporting ------------------------------------------------------------------------
    def remove(self, device: torch.device | str | None = None) -> None:
        """Undo streaming: every streamed tensor becomes an ordinary tensor on `device` (default: the GPU)."""
        dev = torch.device(device) if device is not None else self.device
        torch.cuda.synchronize(self.device)
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for i, refs in enumerate(self.refs):
            for r in refs:
                raw = self.host[i][r.offset:r.offset + r.nbytes].clone()      # standalone, unpinned bytes
                t = raw.view(r.dtype).reshape(r.shape)
                r.set(t.to(dev) if dev.type != "cpu" else t)
        self.slots.clear()
        self.owner = [-1] * self.n_slots
        unpin_host(self._registered)
        self.host = [None] * len(self.layers)
        self.finalized = False

    def summary(self) -> dict[str, Any]:
        return {"layers": len(self.layers), "prefetch": self.prefetch, "slots": self.n_slots,
                "layer_mb": round(max(self.layer_bytes) / 2**20, 2) if self.layer_bytes else 0,
                "slot_mb_total": round(sum(_nbytes(s) for s in self.slots) / 2**20, 2),
                "host_mb_total": round(sum(self.layer_bytes) / 2**20, 2),
                "host_pinned_exact": len(self._registered) == len(self.layers), **self.stats}

    def __del__(self):          # best effort: unpin host buffers we registered
        unpin_host(getattr(self, "_registered", []))


def stream_layers(model: nn.Module, layers: Iterable[nn.Module], prefetch: int = 1,
                  device: torch.device | str | None = None,
                  prepare: Callable[[nn.Module], Any] | None = None, keep: Keep | None = None) -> LayerStreamer:
    """Stream the frozen weights of `layers` (run in this order) from pinned host RAM; return the streamer.

    The layers may start on the CPU or the GPU. `prepare(layer)` runs on each layer just before it is
    adopted (e.g. NF4 quantisation on the GPU), so only one layer's full-precision weights are on the
    GPU at a time. Tensors shared between layers, or with the rest of the model (tied weights), are not
    streamed; they stay resident. Every other parameter of the layers is base weight: it is streamed and
    frozen, except those `keep(name, param)` selects. The default keeps PEFT adapters ('lora_') and, if
    some layer parameter is already frozen (PEFT applied first), whatever still requires grad. Parameters
    and buffers outside the layers are moved to the device too, so the returned model is ready to run.
    """
    layers = list(layers)
    if keep is None:
        keep = default_keep(any(not p.requires_grad for layer in layers for p in layer.parameters()))
    st = LayerStreamer(layers, prefetch, device, keep)
    layer_ids = {id(m) for layer in layers for m in layer.modules()}
    outside: set[tuple[str, int]] = set()
    for m in model.modules():
        if id(m) in layer_ids:
            continue
        for t in list(m._parameters.values()) + list(m._buffers.values()):
            if t is not None:
                outside.add(_storage_key(t))
    cross: dict[tuple[str, int], set[int]] = {}           # weights tied across layers stay resident too
    for i, layer in enumerate(layers):
        for p in layer.parameters():
            cross.setdefault(_storage_key(p), set()).add(i)
    outside |= {k for k, s in cross.items() if len(s) > 1}
    for i, layer in enumerate(layers):
        if prepare is not None:
            prepare(layer)
        uses: dict[tuple[str, int], int] = {}
        for r in _layer_refs(layer, keep):
            k = _storage_key(r.get())
            uses[k] = uses.get(k, 0) + 1
        shared = {k for k, n in uses.items() if n > 1} | (set(uses) & outside)
        st.adopt(i, resident=frozenset(shared))
        for r in _layer_refs(layer, keep):                   # shared tensors: plain resident copies
            t = r.get()
            if _storage_key(t) in shared and t.device != st.device:
                r.set(t.to(st.device))
        for r in st.refs[i]:
            outside.add(_storage_key(r.get()))               # never adopt the same bytes twice
    st.finalize()
    for m in model.modules():                                # the rest of the model: resident on the GPU
        if id(m) in layer_ids or getattr(m, "_stream_offload_cpu", False):
            continue
        for name, p in m._parameters.items():
            if p is not None and p.device != st.device:
                p.data = p.data.to(st.device)
        for name, b in m._buffers.items():
            if b is not None and b.device != st.device:
                m._buffers[name] = b.to(st.device)
    return st


def cpu_input_embeddings(model: nn.Module, device: torch.device | str = "cuda") -> nn.Module:
    """Keep the frozen input-embedding table in host RAM. The lookup runs on the CPU and only the looked-up
    rows (batch x seq x hidden) cross PCIe. Call before stream_layers() so the table never goes to the GPU.

    Saves vocab x hidden x 2 bytes of VRAM (1.2 GB for Qwen3-8B). Untied embeddings only: a tied lm_head
    needs the same table on the GPU.
    """
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    if head is not None and head.weight is emb.weight:
        raise ValueError("cpu_input_embeddings: embeddings are tied to lm_head, which needs them on the GPU")
    dev = torch.device(device)
    emb.to("cpu")
    emb.weight.requires_grad_(False)
    emb._stream_offload_cpu = True
    emb.register_forward_pre_hook(lambda mod, args: (args[0].to("cpu"),) + tuple(args[1:]))
    emb.register_forward_hook(lambda mod, args, out: out.to(dev))
    return emb


def quantize_nf4_(module: nn.Module, device: torch.device | str = "cuda", compute_dtype: torch.dtype = torch.bfloat16,
                  double_quant: bool = True, skip: Iterable[str] = ()) -> nn.Module:
    """Replace every nn.Linear under `module` with a bitsandbytes NF4 Linear4bit, quantised on `device`.

    Same settings as transformers' BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=double_quant, bnb_4bit_compute_dtype=compute_dtype). The full-precision
    weight is moved to the device one Linear at a time.
    """
    import bitsandbytes as bnb
    skip = tuple(skip)
    for name, child in list(module.named_modules()):
        for cname, sub in list(child.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not isinstance(sub, nn.Linear) or isinstance(sub, bnb.nn.Linear4bit) or any(s in full for s in skip):
                continue
            q = bnb.nn.Linear4bit(sub.in_features, sub.out_features, bias=sub.bias is not None,
                                  compute_dtype=compute_dtype, compress_statistics=double_quant, quant_type="nf4",
                                  quant_storage=torch.uint8, device="meta")
            q.weight = bnb.nn.Params4bit(sub.weight.data.to(device, compute_dtype), requires_grad=False,
                                         compress_statistics=double_quant, quant_type="nf4",
                                         quant_storage=torch.uint8, module=q)
            if sub.bias is not None:
                q.bias = nn.Parameter(sub.bias.data.to(device, compute_dtype), requires_grad=False)
            q = q.to(device)
            q.train(sub.training)
            setattr(child, cname, q)
    return module


def find_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """The nn.ModuleList holding the most parameters (e.g. model.model.layers): the decoder stack.

    By size, not by block type, so hybrid stacks (e.g. linear-attention + attention layers) and VLMs (vision
    blocks vs language layers) resolve to the language model's layers.
    """
    best, best_n = None, 0
    for m in model.modules():
        if isinstance(m, nn.ModuleList) and len(m) >= 2:
            n = sum(p.numel() for p in m.parameters())
            if n > best_n:
                best, best_n = m, n
    if best is None:
        raise ValueError("no decoder layer stack (nn.ModuleList) found")
    return list(best)


def h2d_bandwidth(nbytes: int = 256 * 2**20, iters: int = 10, device: str = "cuda") -> dict[str, float]:
    """Host-to-device / device-to-host GB/s for pinned and pageable host memory (CUDA event timing)."""
    dev = torch.device(device)
    out = {}
    gpu = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    for kind in ("pinned", "pageable"):
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=(kind == "pinned"))
        host.fill_(1)
        for direction in ("h2d", "d2h"):
            src, dst = (host, gpu) if direction == "h2d" else (gpu, host)
            dst.copy_(src, non_blocking=True)
            torch.cuda.synchronize(dev)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            c0 = time.perf_counter()
            for _ in range(iters):
                dst.copy_(src, non_blocking=True)
            cpu_s = time.perf_counter() - c0          # how long the host thread was blocked issuing the copies
            t1.record()
            torch.cuda.synchronize(dev)
            gpu_s = t0.elapsed_time(t1) / 1e3
            out[f"{direction}_{kind}_gbs"] = round(nbytes * iters / gpu_s / 1e9, 2)
            out[f"{direction}_{kind}_host_blocked_pct"] = round(100 * min(1.0, cpu_s / gpu_s), 1)
    return out
