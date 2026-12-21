"""Fused kernels and attention backend for the HF-model trainers on the laptop GPU (sm_89, bf16).

Shared by train_s2.py and actor/train_actor.py. Everything here is opt-in by hardware: Triton and Liger
are used only when the CUDA compute capability is >= 8 (Ampere or newer). On Kaggle T4 (sm_75) and P100
(sm_60) every function is a no-op or returns the plain-PyTorch choice, because Triton >= 3.3 lacks tensor
cores below sm_80 and Liger has open fp16/GradScaler gradient bugs (docs/models/systems-roadmap.md B.1, E).

The module is named fused_kernels (not kernels) on purpose: the training scripts put their own directory
first on sys.path, and a local `kernels.py` would shadow the HuggingFace `kernels` package that
transformers uses for its flash-attention fallback.

    apply_fused_kernels(model, arch)       Liger RMSNorm / RoPE / SwiGLU patches on a loaded HF model
    fused_linear_ce(hidden, weight, tgt)   lm_head + cross-entropy without the logits tensor
    resolve_attn(choice)                   "auto" | "sdpa" | "flash_attention_2" -> a usable implementation
    load_pretrained(cls, base, attn, ...)  from_pretrained with that implementation and an sdpa fallback

Torch and Liger are imported lazily, so the module imports (and its capability gate runs) without them.
"""
from __future__ import annotations

import importlib.util
import inspect
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

MIN_MAJOR = 8                       # Ampere+: tensor-core Triton, real bf16, FA2
# HF model_type -> Liger patch. qwen3_5 is the Gated-DeltaNet hybrid (Qwen3.5); the *_vl types cover
# the vision-language checkpoints (GUI-Owl is qwen3_vl), whose language tower is patched as well.
LIGER_FAMILIES = ("qwen2", "qwen2_vl", "qwen2_5_vl", "qwen3", "qwen3_vl", "qwen3_5")
# kernels a Liger patch accepts as an argument but does not implement (read from liger-kernel 0.8.7)
LIGER_NOT_PATCHED = {"qwen3_vl": ("swiglu",)}
FA2_HUB_REPO = "kernels-community/flash-attn2"
FA2_HUB_VERSION = 4                 # same pin transformers uses for its own fallback

Log = Callable[[str], None]
_AUTO: Any = object()               # "detect the capability"; an explicit None means "no CUDA device"


def _say(msg: str) -> None:
    print(f"[fused_kernels] {msg}", file=sys.stderr, flush=True)


def cuda_capability() -> tuple[int, int] | None:
    """(major, minor) of CUDA device 0, or None when torch or CUDA is missing."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability(0))        # type: ignore[return-value]


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class KernelReport:
    """What apply_fused_kernels did. `flce` says fused_linear_ce() may be used for the loss."""
    applied: list[str] = field(default_factory=list)
    flce: bool = False
    reason: str = ""                 # why nothing (or less) was applied; empty when everything asked for is on
    arch: str = ""

    @property
    def active(self) -> bool:
        return bool(self.applied) or self.flce

    def summary(self) -> str:
        if not self.active:
            return f"fused kernels off: {self.reason}"
        on = list(self.applied) + (["fused-linear-ce"] if self.flce else [])
        return f"fused kernels on ({self.arch}): {', '.join(on)}" + (f" [{self.reason}]" if self.reason else "")

    def as_dict(self) -> dict[str, Any]:
        return {"arch": self.arch, "applied": self.applied, "fused_linear_ce": self.flce, "reason": self.reason}


def _norm_arch(arch: str) -> str:
    return arch.lower().replace("-", "_").replace(".", "_")


def _liger_fn(key: str):
    """The installed Liger version's patch function for a model type, or None."""
    from liger_kernel.transformers import monkey_patch
    return getattr(monkey_patch, f"apply_liger_kernel_to_{key}", None)


def apply_fused_kernels(model, arch: str | None = None, *, rms_norm: bool = True, rope: bool = True,
                        swiglu: bool = True, fused_linear_cross_entropy: bool = True,
                        capability: Any = _AUTO, log: Log = _say) -> KernelReport:
    """Patch `model` (an already loaded, not yet PEFT-wrapped HF model) with Liger's fused kernels.

    Returns a KernelReport; never raises for an unsupported setup (old GPU, no liger-kernel, unknown
    architecture, a Liger version without a patch for it): the model is left untouched and the reason is
    logged. Gate: CUDA capability >= 8, so T4 / P100 are always a no-op.

    RMSNorm, RoPE and SwiGLU are patched in place. Fused-linear-cross-entropy is NOT installed as the
    model's forward (our trainers compute the loss themselves on the answer positions); instead
    report.flce tells the caller it may call fused_linear_ce(hidden, lm_head.weight, targets).
    """
    arch = _norm_arch(arch or getattr(getattr(model, "config", None), "model_type", "") or "")
    rep = KernelReport(arch=arch)
    cap = cuda_capability() if capability is _AUTO else capability

    def off(reason: str) -> KernelReport:
        rep.reason = reason
        log(rep.summary())
        return rep

    if cap is None:
        return off("no CUDA device")
    if cap[0] < MIN_MAJOR:
        return off(f"compute capability {cap[0]}.{cap[1]} < {MIN_MAJOR}.0 (Triton has no tensor cores here)")
    if not _has("liger_kernel"):
        return off("liger-kernel is not installed")
    if arch not in LIGER_FAMILIES:
        return off(f"no Liger patch wired for model type {arch!r} (supported: {', '.join(LIGER_FAMILIES)})")
    try:
        fn = _liger_fn(arch)
    except Exception as e:                                  # noqa: BLE001  (a broken liger install must not stop training)
        return off(f"liger-kernel import failed: {type(e).__name__}: {e}")
    if fn is None:
        return off(f"installed liger-kernel has no apply_liger_kernel_to_{arch}")

    want = {"rope": rope, "rms_norm": rms_norm, "swiglu": swiglu}
    params = inspect.signature(fn).parameters
    kw: dict[str, Any] = {k: v for k, v in want.items() if k in params}
    skipped = [k for k, v in want.items() if v and (k not in params or k in LIGER_NOT_PATCHED.get(arch, ()))]
    # we compute the loss ourselves, so neither Liger's CE nor its model-forward FLCE is installed
    for k in ("cross_entropy", "fused_linear_cross_entropy"):
        if k in params:
            kw[k] = False
    if "model" in params:
        kw["model"] = model
    try:
        fn(**kw)
    except Exception as e:                                  # noqa: BLE001
        return off(f"liger patch for {arch} failed: {type(e).__name__}: {e}")
    rep.applied = [k for k in want if want[k] and k not in skipped]
    if skipped:
        rep.reason = f"this liger version cannot patch {', '.join(skipped)} for {arch}"
    if fused_linear_cross_entropy:
        try:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # noqa: F401
            rep.flce = True
        except Exception as e:                              # noqa: BLE001
            rep.reason = (rep.reason + "; " if rep.reason else "") + f"FLCE unavailable: {type(e).__name__}"
    log(rep.summary())
    return rep


def fused_linear_ce(hidden, weight, target, *, reduction: str = "sum", ignore_index: int = -100):
    """Cross-entropy of `hidden @ weight.T` against `target` without materialising the logits.

    hidden: (N, H) hidden states at the positions that are trained on; weight: lm_head.weight (V, H);
    target: (N,). Liger chunks the projection and computes the gradient inside the kernel, so peak memory is
    independent of the vocabulary size and the lm_head forward is not recomputed in backward.
    Only call when report.flce is True.
    """
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    loss = LigerFusedLinearCrossEntropyLoss(reduction=reduction, ignore_index=ignore_index)
    return loss(weight, hidden.to(weight.dtype) if hidden.dtype != weight.dtype else hidden, target)


# ---------------------------------------------------------------------------------------------- attention

def _fa2_available() -> tuple[bool, str]:
    """FlashAttention-2 usable by transformers: the flash-attn wheel, else a prebuilt Hub kernel."""
    if _has("flash_attn"):
        return True, "flash-attn package"
    if not _has("kernels"):
        return False, "neither flash-attn nor the HF `kernels` package is installed"
    try:
        from kernels import get_kernel
        get_kernel(FA2_HUB_REPO, version=FA2_HUB_VERSION)
        return True, f"HF kernels hub ({FA2_HUB_REPO} v{FA2_HUB_VERSION})"
    except Exception as e:                                  # noqa: BLE001  (no build for this torch/CUDA, or offline)
        return False, f"no prebuilt {FA2_HUB_REPO} for this torch/CUDA ({type(e).__name__})"


def resolve_attn(choice: str = "auto", *, capability: Any = _AUTO,
                 log: Log = _say) -> str:
    """Map --attn {sdpa,flash_attention_2,auto} to the attn_implementation to load with.

    auto = flash_attention_2 when capability >= 8 and FA2 is importable (package or Hub kernel), else sdpa.
    An explicit flash_attention_2 on a pre-Ampere GPU or without a usable FA2 also falls back to sdpa.
    """
    if choice not in ("auto", "sdpa", "flash_attention_2"):
        raise ValueError(f"--attn must be auto, sdpa or flash_attention_2, got {choice!r}")
    if choice == "sdpa":
        return "sdpa"
    cap = cuda_capability() if capability is _AUTO else capability
    if cap is None or cap[0] < MIN_MAJOR:
        log(f"attention: sdpa (FA2 needs compute capability >= {MIN_MAJOR}, have {cap})")
        return "sdpa"
    ok, why = _fa2_available()
    if not ok:
        log(f"attention: sdpa ({why})")
        return "sdpa"
    log(f"attention: flash_attention_2 via {why}")
    return "flash_attention_2"


def load_pretrained(auto_cls, base: str, attn: str = "auto", *, capability: Any = _AUTO,
                    log: Log = _say, **kw):
    """auto_cls.from_pretrained(base, attn_implementation=resolve_attn(attn), **kw), falling back to sdpa
    if the FlashAttention-2 load itself fails. Returns (model, implementation_used)."""
    impl = resolve_attn(attn, capability=capability, log=log)
    if impl != "sdpa":
        try:
            return auto_cls.from_pretrained(base, attn_implementation=impl, **kw), impl
        except (ImportError, ValueError, OSError) as e:
            log(f"attention: {impl} failed to load ({type(e).__name__}: {e}); falling back to sdpa")
    return auto_cls.from_pretrained(base, attn_implementation="sdpa", **kw), "sdpa"
