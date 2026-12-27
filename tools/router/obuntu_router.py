#!/usr/bin/env python3
"""Obuntu Unified Specialist Router & Hardware-Aware Kernel Profile Engine.

Presents one single routing entrypoint across every Obuntu open-weight specialist model:
  - obuntu-s1 (17.5 MB MIT ONNX int8, 0.85 ms CPU): instant command/route decision
  - obuntu-actor-pointer (17.2 MB MIT ONNX int8, 24 ms CPU): 100% unseen-app structured element clicker
  - obuntu-actor-lite (332 MiB Apache-2.0 GGUF Q4_K_M): English-pruned CPU text-element & Gym actor
  - obuntu-actor (1.50 GiB Apache-2.0 GGUF Q5_K_M + mmproj): lightweight 2B visual actor
  - obuntu-actor-pro (1.96 GiB + 433 MiB MIT GGUF IQ4_XS + mmproj): 4B Pro visual actor + 3-stage GroundCascade
  - obuntu-s2 (1.0 GiB Apache-2.0 GGUF Q4_K_M): multi-step task planner & safety gate
  - obuntu-ocr (3.1 MB MIT ONNX QDQ int8, 2.6 ms/crop CPU) + obuntu-screen-det (6.4 MB MIT ONNX)
  - obuntu-verifier (4.1 KB MIT JSON, 0.5 ms CPU): post-action state delta verifier
  - obuntu-stt-en (161 MiB MIT CTranslate2 int8, 4.1x RT CPU): modular English speech-to-text

Automatically selects the right tier (`ultra_low` <540 MB pure CPU, `cpu_standard`, or `gpu_pro`)
and emits tuned kernel flags (CUDA FlashAttention + q8_0 KV cache + `--image-min-tokens 1024`,
or AVX-VNNI / AVX2 / NEON + ONNX Runtime `ORT_ENABLE_ALL`) so the stack runs fast on low-end CPUs
and scales seamlessly to desktop/laptop GPUs with zero quality loss.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any

import specialist_mode as SM


@dataclasses.dataclass(frozen=True)
class HardwareProfile:
    vram_mib: int
    ram_gib: float
    cpu_cores: int
    arch: str
    simd: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class RouteDecision:
    specialist: str
    tier: str
    reason: str
    cascade_stages: int
    engine: str
    engine_flags: tuple[str, ...]


def detect_simd() -> tuple[str, ...]:
    arch = platform.machine().lower()
    if arch in ("aarch64", "arm64"):
        return ("neon", "dotprod")
    flags: list[str] = []
    try:
        txt = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        for feat in ("avx512_vnni", "avx512f", "avx_vnni", "avx2", "fma", "f16c"):
            if feat in txt:
                flags.append(feat)
    except OSError:
        pass
    return tuple(flags)


def detect_hardware() -> HardwareProfile:
    vram = 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip().splitlines()
        if out:
            vram = max(int(line.strip()) for line in out if line.strip().isdigit())
    except Exception:
        vram = 0

    ram_gib = 8.0
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / (1024 * 1024), 1)
                break
    except OSError:
        pass

    cores = max(1, os.cpu_count() or 4)
    return HardwareProfile(
        vram_mib=vram,
        ram_gib=ram_gib,
        cpu_cores=cores,
        arch=platform.machine().lower(),
        simd=detect_simd(),
    )


def select_tier(hw: HardwareProfile) -> str:
    """Choose hardware-appropriate model tier: `gpu_pro`, `cpu_standard`, or `ultra_low`."""
    if hw.vram_mib >= 5500:
        return "gpu_pro"
    if hw.ram_gib >= 7.5:
        return "cpu_standard"
    return "ultra_low"


def llama_kernel_flags(hw: HardwareProfile, *, vision: bool = False) -> tuple[str, ...]:
    """Return optimal llama-server kernel & memory flags for the detected GPU/CPU."""
    if hw.vram_mib >= 5500:
        flags = [
            "--n-gpu-layers", "99",
            "--parallel", "1",
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--ctx-size", "4096",
            "--jinja",
        ]
        if vision:
            flags.extend(["--image-min-tokens", "1024"])
        return tuple(flags)

    # Pure CPU / low-end device tuning: bind to physical-core half so AVX2/VNNI caches stay hot
    threads = max(2, min(8, hw.cpu_cores // 2 if hw.cpu_cores >= 4 else hw.cpu_cores))
    flags = [
        "--n-gpu-layers", "0",
        "--threads", str(threads),
        "--parallel", "1",
        "--ctx-size", "2048" if hw.ram_gib < 7.5 else "4096",
        "--jinja",
    ]
    if vision:
        flags.extend(["--image-min-tokens", "1024"])
    return tuple(flags)


def onnx_kernel_flags(hw: HardwareProfile) -> tuple[str, ...]:
    """Return optimal ONNX Runtime CPU execution settings (AVX-VNNI / AVX2 / NEON QDQ INT8)."""
    threads = max(1, min(4, hw.cpu_cores // 2 if hw.cpu_cores >= 4 else hw.cpu_cores))
    isa = hw.simd[0] if hw.simd else "generic"
    return (f"ort_opt=ORT_ENABLE_ALL", f"intra_threads={threads}", f"simd={isa}", "provider=CPUExecutionProvider")


def _hw_flags(hw: HardwareProfile) -> dict[str, tuple[str, ...]]:
    cpu_hw = dataclasses.replace(hw, vram_mib=0)
    return {
        "onnx": onnx_kernel_flags(hw),
        "llama_cpu": llama_kernel_flags(cpu_hw, vision=False),
        "llama_gpu": llama_kernel_flags(hw, vision=False),
        "llama_vision": llama_kernel_flags(hw, vision=True),
        "stt": (f"cpu_threads={max(2, min(8, hw.cpu_cores // 2))}", "compute_type=int8"),
    }


def route_job(
    job: str,
    hw: HardwareProfile,
    *,
    has_structured_tree: bool = False,
    pointer_conf: float = 0.0,
    needs_vision: bool = False,
    neon: bool | None = None,
    neon_ready: bool | None = None,
    local_vision: bool | None = None,
    pointer_min_conf: float = 0.92,
) -> SM.SpecialistDecision:
    """Specialist mode: smallest local model that can do this job on this machine."""
    return SM.decide(
        job,
        tier=select_tier(hw),
        hw_flags=_hw_flags(hw),
        has_structured_tree=has_structured_tree,
        pointer_conf=pointer_conf,
        pointer_min_conf=pointer_min_conf,
        needs_vision=needs_vision,
        neon=neon,
        neon_ready=neon_ready,
        local_vision=local_vision,
    )


def route_request(
    *,
    s1_route: str,
    hw: HardwareProfile,
    has_structured_tree: bool = False,
    pointer_conf: float = 0.0,
    needs_vision: bool = False,
    is_audio: bool = False,
    screen_width: int = 1920,
    pointer_min_conf: float = 0.92,
) -> RouteDecision:
    """Single-entrypoint specialist router combining all Obuntu open-weight models."""
    tier = select_tier(hw)

    if is_audio:
        return RouteDecision(
            specialist="obuntu-stt-en",
            tier=tier,
            reason="Modular MIT CTranslate2 int8 English STT specialist (4.1x realtime CPU)",
            cascade_stages=1,
            engine="ctranslate2-int8",
            engine_flags=(f"cpu_threads={max(2, min(8, hw.cpu_cores // 2))}", "compute_type=int8"),
        )

    route = (s1_route or "").strip().lower()
    if route in ("command", "os", "native", "cli", "browser_cli"):
        return RouteDecision(
            specialist="obuntu-s1",
            tier=tier,
            reason="Direct native OS / Hyprland / Browser CLI execution via 0.85 ms MIT S1 router",
            cascade_stages=1,
            engine="onnxruntime-int8",
            engine_flags=onnx_kernel_flags(hw),
        )

    if route in ("verify", "verifier"):
        return RouteDecision(
            specialist="obuntu-verifier",
            tier=tier,
            reason="0.5 ms MIT step/goal state-delta verifier",
            cascade_stages=1,
            engine="python-native",
            engine_flags=("pure-cpu",),
        )

    if route in ("plan", "s2", "multi_step"):
        if tier == "ultra_low":
            return RouteDecision(
                specialist="obuntu-actor-lite",
                tier=tier,
                reason="Ultra-low RAM profile (<540 MB): routing planning step to 332 MiB Qwen3-0.6B English-pruned GGUF",
                cascade_stages=1,
                engine="llama-server",
                engine_flags=llama_kernel_flags(hw, vision=False),
            )
        return RouteDecision(
            specialist="obuntu-s2",
            tier=tier,
            reason="Multi-step task planning & safety gating via 1.0 GiB English-pruned S2 (98.75% ask_ok)",
            cascade_stages=1,
            engine="llama-server",
            engine_flags=llama_kernel_flags(hw, vision=False),
        )

    # Computer-use action step: prefer 24 ms MIT Actor-Pointer on confident structured AT-SPI2 / DOM trees
    if has_structured_tree and not needs_vision:
        if pointer_conf >= pointer_min_conf:
            return RouteDecision(
                specialist="obuntu-actor-pointer",
                tier=tier,
                reason="High-confidence structured AT-SPI2 / Browser DOM click via 24 ms MIT pointer (100% unseen apps)",
                cascade_stages=1,
                engine="onnxruntime-int8",
                engine_flags=onnx_kernel_flags(hw),
            )
        return RouteDecision(
            specialist="obuntu-actor-lite",
            tier=tier,
            reason="Structured element/Gym action via 332 MiB English-pruned Qwen3-0.6B (1.30 s/step CPU)",
            cascade_stages=1,
            engine="llama-server",
            engine_flags=llama_kernel_flags(hw, vision=False),
        )

    # Visual grounding / icon / canvas click
    stages = 3 if screen_width >= 1400 else 1
    if tier == "gpu_pro":
        return RouteDecision(
            specialist="obuntu-actor-pro",
            tier=tier,
            reason="4B MIT IQ4_XS visual actor + 3-stage GroundCascade (63.2% ScreenSpot-Pro, 67.5% OSWorld-G)",
            cascade_stages=stages,
            engine="llama-server",
            engine_flags=llama_kernel_flags(hw, vision=True),
        )
    if tier == "cpu_standard":
        return RouteDecision(
            specialist="obuntu-actor",
            tier=tier,
            reason="2B English-pruned visual actor + GroundCascade for CPU-only systems (1.50 GiB)",
            cascade_stages=stages,
            engine="llama-server",
            engine_flags=llama_kernel_flags(hw, vision=True),
        )
    return RouteDecision(
        specialist="obuntu-screen-det+obuntu-ocr+obuntu-actor-pointer",
        tier=tier,
        reason="Ultra-low RAM (<540 MB) pure-CPU MIT visual cascade (screen-det + 2.6 ms QDQ INT8 OCR + pointer)",
        cascade_stages=1,
        engine="onnxruntime-int8",
        engine_flags=onnx_kernel_flags(hw),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default="act", help="S1 route label (command|plan|act|verify)")
    ap.add_argument("--job", default="", help="Specialist-mode job (speech|command|plan|pick|ground|verify|chat|code|...)")
    ap.add_argument("--structured", action="store_true", help="AT-SPI2 / Browser DOM element tree available")
    ap.add_argument("--pointer-conf", type=float, default=0.0, help="obuntu-actor-pointer top-1 softmax confidence")
    ap.add_argument("--vision", action="store_true", help="Visual screenshot grounding required")
    ap.add_argument("--audio", action="store_true", help="Spoken audio input")
    ap.add_argument("--neon", action="store_true", help="Opt in to the optional local Neon neural layer")
    ap.add_argument("--local-vision", action="store_true", help="Opt in to optional local Actor / Actor Pro vision")
    ap.add_argument("--screen-width", type=int, default=1920)
    ap.add_argument("--describe", action="store_true", help="Print the specialist-mode catalog")
    a = ap.parse_args(argv)

    if a.describe:
        print(json.dumps(SM.describe(), indent=2))
        return 0

    hw = detect_hardware()
    if a.job or a.neon or a.local_vision:
        job = a.job or ("speech" if a.audio else "pick" if a.route == "act" else a.route)
        dec = route_job(
            job, hw,
            has_structured_tree=a.structured,
            pointer_conf=a.pointer_conf,
            needs_vision=a.vision,
            neon=True if a.neon else None,
            local_vision=True if a.local_vision else None,
        )
        print(json.dumps({
            "hardware": dataclasses.asdict(hw),
            "mode": "specialist",
            "decision": dataclasses.asdict(dec),
        }, indent=2))
        return 0

    dec = route_request(
        s1_route=a.route,
        hw=hw,
        has_structured_tree=a.structured,
        pointer_conf=a.pointer_conf,
        needs_vision=a.vision,
        is_audio=a.audio,
        screen_width=a.screen_width,
    )
    print(json.dumps({"hardware": dataclasses.asdict(hw), "decision": dataclasses.asdict(dec)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
