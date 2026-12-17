#!/usr/bin/env python3
"""Kaggle GPU runner for pretraining Obuntu's 100% from-scratch `obuntu-enc` v2 encoder.

Trains strictly on openly licensed public corpora (FineWeb-Edu ODC-By 1.0, UK Hansard OPL v3.0,
GOV.UK OGL v3.0) plus synthetic Obuntu domain text generated from public repos. Never uses any
personal data or evaluation sets. Designed to finish cleanly inside Kaggle's 12-hour GPU limit
and save resumable checkpoints + final `obuntu-enc.pt` into `/kaggle/working/obuntu-enc-v2/`.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
AI_DIR = WORK / "obuntu-ai"
OS_DIR = WORK / "obuntu"
DATA_DIR = WORK / "scratch-data"
OUT_DIR = WORK / "obuntu-enc-v2"


def sh(cmd: list[str], *, cwd: pathlib.Path | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    if not AI_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/obuntu-os/obuntu-ai.git", str(AI_DIR)])
    if not OS_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/obuntu-os/obuntu.git", str(OS_DIR)])

    sh([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "pyarrow", "huggingface_hub"])

    env = dict(os.environ, OBUNTU_OS_DIR=str(OS_DIR), CUDA_VISIBLE_DEVICES="0")
    raw_dir = WORK / "scratch-raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not (DATA_DIR / "tokenizer.json").is_file():
        sh(
            [
                sys.executable, str(AI_DIR / "tools/training/scratch/prepare_corpus.py"),
                "--raw", str(raw_dir),
                "--out", str(DATA_DIR),
                "--stage", "all",
                "--uk",
            ],
            cwd=AI_DIR,
            env=env,
        )

    sh(
        [
            sys.executable, str(AI_DIR / "tools/training/scratch/pretrain_mlm.py"),
            "--data", str(DATA_DIR),
            "--out", str(OUT_DIR),
            "--arch", "v2",
            "--layers", "8",
            "--d", "384",
            "--heads", "6",
            "--bs", "128",
            "--accum", "2",
            "--lr", "1.5e-3",
            "--warmup", "2000",
            "--steps", "80000",
            "--mem_frac", "0",
            "--need_mb", "0",
            "--max_minutes", "630",
            "--ckpt_minutes", "20",
            "--resume",
        ],
        cwd=AI_DIR,
        env=env,
    )
    print("Finished Kaggle run; artifacts in:", OUT_DIR, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
