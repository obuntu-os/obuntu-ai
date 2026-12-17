#!/usr/bin/env python3
"""Kaggle GPU runner for pretraining Obuntu's 100% from-scratch `obuntu-enc` v2 encoder.

Trains strictly on openly licensed public corpora (FineWeb-Edu ODC-By 1.0, UK Hansard OPL v3.0,
GOV.UK OGL v3.0) plus synthetic Obuntu domain text generated from public repos. Never uses any
personal data or evaluation sets. Designed to finish cleanly inside Kaggle's 12-hour GPU limit
and save resumable checkpoints + final `obuntu-enc.pt` into `/kaggle/working/obuntu-enc-v2/`.

If a pre-tokenized public corpus dataset (containing `tokenizer.json` and `corpus/*.u16`) is
mounted under `/kaggle/input/`, training starts immediately without spending CPU time tokenizing.
Otherwise, the runner downloads public FineWeb-Edu + UK Hansard shards from HuggingFace and builds
the corpus automatically.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
AI_DIR = WORK / "obuntu-ai"
OS_DIR = WORK / "obuntu"
DATA_DIR = WORK / "scratch-data"
OUT_DIR = WORK / "obuntu-enc-v2"

FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
HANSARD_REV = "c88adc44309aa255a41b51cef93ba783f775fe23"


def sh(cmd: list[str], *, cwd: pathlib.Path | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def find_pretokenized_input() -> pathlib.Path | None:
    """Return a mounted Kaggle dataset dir that already has tokenizer.json + corpus/domain.u16."""
    if not INPUT.is_dir():
        return None
    for tok in sorted(INPUT.rglob("tokenizer.json")):
        root = tok.parent
        if (root / "corpus" / "domain.u16").is_file() and (root / "corpus" / "web.u16").is_file():
            return root
    return None


def prepare_standalone_corpus(env: dict[str, str]) -> pathlib.Path:
    """Download public HF shards + generate synthetic Obuntu domain text and tokenize."""
    from huggingface_hub import hf_hub_download

    raw_dir = WORK / "scratch-raw"
    uk_dir = WORK / "scratch-uk"
    s1_dir = WORK / "scratch-s1"
    s2_dir = WORK / "scratch-s2"
    for d in (raw_dir, uk_dir, s1_dir / "actions", s1_dir / "router", s2_dir, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Generate synthetic Obuntu train utterances/router from public repos only
    sh([sys.executable, str(AI_DIR / "tools/datasets/gen_actions.py"), "--out", str(s1_dir / "actions")], cwd=AI_DIR, env=env)
    sh([sys.executable, str(AI_DIR / "tools/datasets/gen_router.py"), "--out", str(s1_dir / "router")], cwd=AI_DIR, env=env)

    # Download public FineWeb-Edu shard 0 (ODC-By 1.0) and UK Hansard shard 0 (OPL v3.0)
    hf_hub_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        repo_type="dataset",
        revision=FINEWEB_REV,
        filename="sample/10BT/000_00000.parquet",
        local_dir=str(raw_dir),
    )
    nested = raw_dir / "sample/10BT/000_00000.parquet"
    if nested.is_file() and not (raw_dir / "000_00000.parquet").exists():
        nested.rename(raw_dir / "000_00000.parquet")

    hf_hub_download(
        repo_id="common-pile/uk_hansard_filtered",
        repo_type="dataset",
        revision=HANSARD_REV,
        filename="uk_hansard-0000.json.gz",
        local_dir=str(uk_dir),
    )

    sh(
        [
            sys.executable, str(AI_DIR / "tools/training/scratch/prepare_corpus.py"),
            "--raw", str(raw_dir),
            "--uk", str(uk_dir),
            "--data", str(s1_dir),
            "--s2", str(s2_dir),
            "--out", str(DATA_DIR),
            "--streams", "domain,hansard,web",
            "--stage", "all",
        ],
        cwd=AI_DIR,
        env=env,
    )
    return DATA_DIR


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    if not AI_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/obuntu-os/obuntu-ai.git", str(AI_DIR)])
    if not OS_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/obuntu-os/obuntu.git", str(OS_DIR)])

    sh([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "pyarrow", "huggingface_hub"])

    env = dict(os.environ, OBUNTU_OS_DIR=str(OS_DIR), CUDA_VISIBLE_DEVICES="0")
    data_root = find_pretokenized_input()
    if data_root is not None:
        print("Using pre-tokenized Kaggle input corpus:", data_root, flush=True)
    elif (DATA_DIR / "tokenizer.json").is_file() and (DATA_DIR / "corpus" / "web.u16").is_file():
        data_root = DATA_DIR
    else:
        data_root = prepare_standalone_corpus(env)

    # Resume from a prior Kaggle kernel output if mounted under /kaggle/input
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if INPUT.is_dir() and not (OUT_DIR / "ckpt.pt").exists():
        for prev in sorted(INPUT.rglob("ckpt.pt")):
            print("Resuming from mounted checkpoint:", prev, flush=True)
            import shutil
            shutil.copy2(prev, OUT_DIR / "ckpt.pt")
            break

    sh(
        [
            sys.executable, str(AI_DIR / "tools/training/scratch/pretrain_mlm.py"),
            "--data", str(data_root),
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
