"""Resolve companion Obuntu OS checkout paths (`overlay/`, `tools/vm/`) and local model storage.

`obuntu-ai` is a standalone repository. Files that live in the main Obuntu OS repository
(`https://github.com/obuntu-os/obuntu`) are located in order:
  1. `OBUNTU_OS_DIR` environment variable
  2. This repository root (when running inside a combined checkout with `overlay/`)
  3. Sibling directory `../obuntu` next to `obuntu-ai`

Pure stdlib; safe to import from any tool or test.
"""
from __future__ import annotations

import os
import pathlib
import sys

AI_REPO = pathlib.Path(__file__).resolve().parent.parent


def find_os_dir() -> pathlib.Path | None:
    """Return the companion Obuntu OS checkout root if present, else None."""
    env = os.environ.get("OBUNTU_OS_DIR", "").strip()
    if env:
        p = pathlib.Path(env).expanduser().resolve()
        return p if p.is_dir() else None
    for cand in (AI_REPO, AI_REPO.parent / "obuntu"):
        if (cand / "overlay").is_dir():
            return cand.resolve()
    return None


def os_dir() -> pathlib.Path:
    """Return the companion Obuntu OS checkout path (may not exist if unset and no sibling exists)."""
    found = find_os_dir()
    if found is not None:
        return found
    env = os.environ.get("OBUNTU_OS_DIR", "").strip()
    if env:
        return pathlib.Path(env).expanduser()
    return AI_REPO.parent / "obuntu"


def overlay_dir() -> pathlib.Path:
    return os_dir() / "overlay"


def obuntu_lib_dir() -> pathlib.Path:
    return overlay_dir() / "usr/local/lib/obuntu"


def vm_tools_dir() -> pathlib.Path:
    return os_dir() / "tools/vm"


def add_obuntu_lib() -> pathlib.Path:
    p = obuntu_lib_dir()
    s = str(p)
    if p.is_dir() and s not in sys.path:
        sys.path.insert(0, s)
    return p


def add_vm_tools() -> pathlib.Path:
    p = vm_tools_dir()
    s = str(p)
    if p.is_dir() and s not in sys.path:
        sys.path.insert(0, s)
    return p


def models_dir() -> pathlib.Path:
    """Local models/datasets directory (never committed to git)."""
    env = os.environ.get("OBUNTU_MODELS_DIR", "").strip()
    if env:
        return pathlib.Path(env).expanduser()
    return pathlib.Path.home() / "obuntu-models"
