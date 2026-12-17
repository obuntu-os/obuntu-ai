#!/usr/bin/env python3
"""Kaggle GPU runner for pretraining Obuntu's 100% from-scratch `obuntu-enc` v2 encoder.

Trains strictly on openly licensed public corpora (FineWeb-Edu ODC-By 1.0, UK Hansard OPL v3.0,
GOV.UK OGL v3.0) plus decontaminated synthetic Obuntu domain text. Never uses any personal data
or evaluation sets. Keeps cloned code and raw shards in `/tmp/obuntu-build` so `/kaggle/working`
only stores clean model artifacts (`obuntu-enc.pt`, `ckpt.pt`, `log.jsonl`).
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
BUILD = pathlib.Path(os.environ.get("OBUNTU_BUILD_DIR", "/tmp/obuntu-build"))
AI_DIR = BUILD / "obuntu-ai"
DATA_DIR = BUILD / "scratch-data"
OUT_DIR = WORK / "obuntu-enc-v2"

FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
HANSARD_REV = "c88adc44309aa255a41b51cef93ba783f775fe23"


def sh(cmd: list[str], *, cwd: pathlib.Path | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def stage_input_seed() -> tuple[pathlib.Path, set[str]]:
    """Link tokenizer.json and any pre-tokenized .u16 streams found under /kaggle/input."""
    corpus = DATA_DIR / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    if not INPUT.is_dir():
        return DATA_DIR, found

    for tok in sorted(INPUT.rglob("tokenizer.json")):
        dst = DATA_DIR / "tokenizer.json"
        if not dst.exists():
            shutil.copy2(tok, dst)
        root = tok.parent
        for name in ("domain", "govuk", "hansard", "web"):
            for cand in (root / "corpus" / f"{name}.u16", root / f"{name}.u16"):
                if cand.is_file():
                    target = corpus / f"{name}.u16"
                    if not target.exists():
                        os.symlink(cand, target)
                    found.add(name)
                    break
        if (DATA_DIR / "tokenizer.json").is_file() and "domain" in found:
            break
    return DATA_DIR, found


def tokenize_missing_public_streams(found: set[str], env: dict[str, str]) -> None:
    """Download & tokenize public FineWeb-Edu and UK Hansard shards if not pre-mounted."""
    missing = [s for s in ("hansard", "web") if s not in found]
    if not missing:
        return

    from huggingface_hub import hf_hub_download

    raw_dir = BUILD / "scratch-raw"
    uk_dir = BUILD / "scratch-uk"
    raw_dir.mkdir(parents=True, exist_ok=True)
    uk_dir.mkdir(parents=True, exist_ok=True)

    if "web" in missing:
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

    if "hansard" in missing:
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
            "--out", str(DATA_DIR),
            "--streams", ",".join(missing),
            "--web_docs", "600000",
            "--stage", "tokenize",
        ],
        cwd=AI_DIR,
        env=env,
    )


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    if not AI_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/obuntu-os/obuntu-ai.git", str(AI_DIR)])

    sh([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "pyarrow", "huggingface_hub"])

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    data_root, found = stage_input_seed()
    if not (data_root / "tokenizer.json").is_file() or "domain" not in found:
        raise SystemExit(
            "Missing pre-tokenized public seed (tokenizer.json + domain.u16) under /kaggle/input/. "
            "Attach the decontaminated public seed dataset before running."
        )
    print("Mounted pre-tokenized streams:", sorted(found), flush=True)
    tokenize_missing_public_streams(found, env)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if INPUT.is_dir() and not (OUT_DIR / "ckpt.pt").exists():
        for prev in sorted(INPUT.rglob("ckpt.pt")):
            print("Resuming from mounted checkpoint:", prev, flush=True)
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
