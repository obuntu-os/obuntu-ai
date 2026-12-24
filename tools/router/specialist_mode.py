#!/usr/bin/env python3
"""Specialist mode: local, Lite-first, no cloud and no token cost.

The CPU floor is always on. Actor Lite is the default model for talking,
planning and every text job. Larger local models are teachers for distillation,
or an optional on-device vision fallback. Cloud and subscription routes are
never chosen.
"""
from __future__ import annotations

import dataclasses
import os
import re
from typing import Any

JOBS = (
    "speech",
    "talk",
    "command",
    "plan",
    "pick",
    "ground",
    "verify",
    "compose",
    "chat",
    "fast",
    "smart",
    "code",
    "summarize",
    "vision",
    "os",
)

CPU_FLOOR = (
    "obuntu-s1",
    "obuntu-actor-pointer",
    "obuntu-actor-lite",
    "obuntu-ocr",
    "obuntu-screen-det",
    "obuntu-verifier",
    "obuntu-stt-en",
)

# Teachers and optional local vision. Never resident, never cloud.
TEACHERS = {
    "ultra_low": (),
    "cpu_standard": ("obuntu-s2", "obuntu-actor"),
    "gpu_pro": ("obuntu-s2", "obuntu-actor-pro"),
}

NEON_ADAPTERS = {
    "plan": "neon-plan",
    "compose": "neon-compose",
    "chat": "neon-chat",
    "talk": "neon-talk",
    "fast": "neon-fast",
    "smart": "neon-smart",
    "code": "neon-code",
    "summarize": "neon-summarize",
    "vision": "neon-vision",
    "ground": "neon-ground",
}

LITE_JOBS = (
    "talk", "plan", "compose", "chat", "fast", "smart", "code", "summarize",
)

CLOUD_MARKERS = ("ai-hub:", "anthropic", "openai", "gemini", "claude-sub", "codex-sub")

# OS-level help: everyday requests the desktop can do without a vision model.
_OS_SETTING = re.compile(
    r"\b(volume|mute|unmute|brightness|dark mode|light mode|night light|do not disturb|"
    r"dnd|wifi|wi-fi|bluetooth|airplane|power saver|theme)\b",
    re.I,
)
_OS_OPEN = re.compile(
    r"\b(open|launch|start|bring up|pull up)\b.+\b(firefox|browser|files|file manager|"
    r"settings|terminal|calculator|editor|calendar)\b",
    re.I,
)
_OS_FILES = re.compile(
    r"\b(create|make|new)\b.+\b(folder|directory)\b|\b(move|rename|trash|delete)\b.+\b(file|folder)\b",
    re.I,
)
_OS_WINDOW = re.compile(r"\b(close|minimi[sz]e|maximi[sz]e)\b.+\b(window|app)\b", re.I)


def os_help(text: str) -> dict[str, str] | None:
    """Return an OS-level action when the request does not need a vision model."""
    t = " ".join((text or "").split())
    if not t:
        return None
    if _OS_SETTING.search(t):
        return {"kind": "set", "specialist": "obuntu-s1", "reason": "A setting change goes to the OS set path."}
    if _OS_OPEN.search(t):
        return {"kind": "open_app", "specialist": "obuntu-s1", "reason": "Opening an app goes to the OS launcher."}
    if _OS_FILES.search(t):
        return {"kind": "files", "specialist": "obuntu-os-files", "reason": "File work goes to the OS files path, not a click loop."}
    if _OS_WINDOW.search(t):
        return {"kind": "window", "specialist": "obuntu-s1", "reason": "Window control goes to the OS window path."}
    return None


@dataclasses.dataclass(frozen=True)
class SpecialistDecision:
    job: str
    specialist: str
    tier: str
    layer: str  # floor | local_vision | neon
    reason: str
    adapter: str
    resident: tuple[str, ...]
    engine: str
    engine_flags: tuple[str, ...]
    local: bool
    token_cost: bool


def neon_requested(flag: bool | None = None) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get("OBUNTU_NEON", "").strip().lower() in ("1", "on", "true", "yes")


def neon_available(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    if not neon_requested():
        return False
    path = os.environ.get("OBUNTU_NEON_MODEL", "").strip()
    return bool(path) and os.path.isfile(path)


def local_vision_requested(flag: bool | None = None) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get("OBUNTU_LOCAL_VISION", "").strip().lower() in ("1", "on", "true", "yes")


def resident_stack(tier: str, *, neon: bool = False) -> tuple[str, ...]:
    stack = list(CPU_FLOOR)
    if neon:
        stack.append("obuntu-neon")
    return tuple(stack)


def on_demand_stack(tier: str) -> tuple[str, ...]:
    return TEACHERS.get(tier, ())


def _decision(
    *,
    job: str,
    specialist: str,
    tier: str,
    layer: str,
    reason: str,
    adapter: str = "",
    neon: bool = False,
    engine: str,
    engine_flags: tuple[str, ...],
) -> SpecialistDecision:
    if any(mark in specialist for mark in CLOUD_MARKERS):
        raise ValueError(f"specialist mode refuses cloud route {specialist}")
    return SpecialistDecision(
        job=job,
        specialist=specialist,
        tier=tier,
        layer=layer,
        reason=reason,
        adapter=adapter,
        resident=resident_stack(tier, neon=neon),
        engine=engine,
        engine_flags=engine_flags,
        local=True,
        token_cost=False,
    )


def decide(
    job: str,
    *,
    tier: str,
    hw_flags: dict[str, tuple[str, ...]],
    has_structured_tree: bool = False,
    pointer_conf: float = 0.0,
    pointer_min_conf: float = 0.92,
    needs_vision: bool = False,
    neon: bool | None = None,
    neon_ready: bool | None = None,
    local_vision: bool | None = None,
) -> SpecialistDecision:
    """Pick the smallest local specialist that can do this job."""
    job = (job or "talk").strip().lower()
    use_neon = neon_available(neon_ready) if neon_ready is not None else (
        neon_requested(neon) and neon_available()
    )
    use_local_vision = local_vision_requested(local_vision)
    onnx = hw_flags["onnx"]
    llama_cpu = hw_flags["llama_cpu"]
    llama_vision = hw_flags.get("llama_vision", llama_cpu)
    stt = hw_flags["stt"]

    if job == "speech":
        return _decision(
            job=job, specialist="obuntu-stt-en", tier=tier, layer="floor",
            reason="Talking starts on the local CPU speech specialist.",
            neon=use_neon, engine="ctranslate2-int8", engine_flags=stt,
        )

    if job in ("command", "os"):
        return _decision(
            job=job, specialist="obuntu-s1" if job == "command" else "obuntu-os-files",
            tier=tier, layer="floor",
            reason="OS-level help runs the setting, app, file or window action directly.",
            neon=use_neon,
            engine="onnxruntime-int8" if job == "command" else "os-native",
            engine_flags=onnx if job == "command" else ("os-files",),
        )

    if job == "verify":
        return _decision(
            job=job, specialist="obuntu-verifier", tier=tier, layer="floor",
            reason="Step checks stay in the local 0.5 ms CPU verifier.",
            neon=use_neon, engine="python-native", engine_flags=("pure-cpu",),
        )

    if job == "pick":
        if has_structured_tree and pointer_conf >= pointer_min_conf:
            return _decision(
                job=job, specialist="obuntu-actor-pointer", tier=tier, layer="floor",
                reason="A confident named element is picked by the local 24 ms CPU pointer.",
                neon=use_neon, engine="onnxruntime-int8", engine_flags=onnx,
            )
        if has_structured_tree:
            return _decision(
                job=job, specialist="obuntu-actor-lite", tier=tier, layer="floor",
                reason="A named element goes to Actor Lite on CPU.",
                neon=use_neon, engine="llama-server", engine_flags=llama_cpu,
            )
        return decide(
            "ground", tier=tier, hw_flags=hw_flags, needs_vision=True,
            neon=neon, neon_ready=use_neon, local_vision=use_local_vision,
        )

    if job in ("ground", "vision") or needs_vision:
        if use_neon and job in NEON_ADAPTERS:
            return _decision(
                job=job, specialist="obuntu-neon", tier=tier, layer="neon",
                adapter=NEON_ADAPTERS[job],
                reason="Optional local Neon vision adapter, after the CPU floor asks for a picture.",
                neon=True, engine="llama-server", engine_flags=llama_vision,
            )
        if use_local_vision and tier == "gpu_pro":
            return _decision(
                job=job, specialist="obuntu-actor-pro", tier=tier, layer="local_vision",
                reason="Optional local Actor Pro vision, this step only. Distil toward Lite.",
                neon=False, engine="llama-server", engine_flags=llama_vision,
            )
        if use_local_vision and tier == "cpu_standard":
            return _decision(
                job=job, specialist="obuntu-actor", tier=tier, layer="local_vision",
                reason="Optional local 2B actor vision, this step only. Distil toward Lite.",
                neon=False, engine="llama-server", engine_flags=llama_cpu,
            )
        return _decision(
            job=job, specialist="obuntu-screen-det+obuntu-ocr+obuntu-actor-pointer",
            tier=tier, layer="floor",
            reason="Vision stays on the local CPU detector, OCR and pointer.",
            neon=False, engine="onnxruntime-int8", engine_flags=onnx,
        )

    if use_neon and job in NEON_ADAPTERS:
        return _decision(
            job=job, specialist="obuntu-neon", tier=tier, layer="neon",
            adapter=NEON_ADAPTERS[job],
            reason=f"Optional local Neon {job} adapter on the shared neural base.",
            neon=True, engine="llama-server", engine_flags=llama_cpu,
        )

    if job in LITE_JOBS or job == "plan":
        return _decision(
            job=job, specialist="obuntu-actor-lite", tier=tier, layer="floor",
            reason=f"{job} stays on Actor Lite: local, CPU, no token cost. Larger models are teachers.",
            neon=False, engine="llama-server", engine_flags=llama_cpu,
        )

    return _decision(
        job=job, specialist="obuntu-actor-lite", tier=tier, layer="floor",
        reason="Unknown jobs fall back to local Actor Lite.",
        neon=False, engine="llama-server", engine_flags=llama_cpu,
    )


def talk_jobs(*, spoken: bool = True, one_step_command: bool = False) -> tuple[str, ...]:
    jobs: list[str] = []
    if spoken:
        jobs.append("speech")
    jobs.append("command")
    if one_step_command:
        jobs.append("verify")
        return tuple(jobs)
    jobs.append("talk")
    return tuple(jobs)


def computer_loop_jobs(
    *,
    spoken: bool = False,
    one_step_command: bool = False,
    structured: bool = False,
    needs_vision: bool = False,
) -> tuple[str, ...]:
    jobs: list[str] = []
    if spoken:
        jobs.append("speech")
    jobs.append("command")
    if one_step_command:
        jobs.append("verify")
        return tuple(jobs)
    jobs.append("plan")
    if structured and not needs_vision:
        jobs.append("pick")
    else:
        jobs.append("ground")
    jobs.append("verify")
    return tuple(jobs)


def describe() -> dict[str, Any]:
    return {
        "mode": "specialist",
        "local_only": True,
        "token_cost": False,
        "default_text_model": "obuntu-actor-lite",
        "cpu_floor": list(CPU_FLOOR),
        "teachers": {k: list(v) for k, v in TEACHERS.items()},
        "local_vision": {
            "opt_in": True,
            "env": "OBUNTU_LOCAL_VISION=on",
        },
        "neon": {
            "opt_in": True,
            "env": "OBUNTU_NEON=on",
            "model_env": "OBUNTU_NEON_MODEL",
            "adapters": dict(NEON_ADAPTERS),
        },
        "jobs": list(JOBS),
    }
