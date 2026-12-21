#!/usr/bin/env python3
"""Build llama.cpp importance-matrix (imatrix) calibration for GGUF quantisation.

Plain round-to-nearest k-quants treat every weight the same. An imatrix records which weights
see large activations on representative text, and `llama-quantize --imatrix` then spends the
4-bit budget where it matters. That is accuracy-preserving at identical file size, which is
why every exporter here should use one (see docs/models/efficiency-roadmap.md, backlog #1).

Calibration text comes ONLY from training data:
  * any input path inside a directory tree marked `.EVAL_ONLY` is refused;
  * any JSONL row with `"EVAL_ONLY": true` is skipped.

Usage:
  make_imatrix.py calib  --out calib.txt  train1.jsonl [train2.jsonl ...] [--max-rows 4000]
  make_imatrix.py run    --llama-bin DIR --model model-f16.gguf --calib calib.txt --out model.imatrix
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import shutil
import subprocess
import sys
from typing import Any, Iterable

EVAL_MARKER = ".EVAL_ONLY"


def is_eval_path(path: pathlib.Path) -> bool:
    """True if `path` or any parent directory carries an `.EVAL_ONLY` marker."""
    p = path.resolve()
    for d in [p if p.is_dir() else p.parent, *p.parents]:
        if (d / EVAL_MARKER).exists():
            return True
    return False


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                parts.append(str(c.get("text", "")))
            elif isinstance(c, str):
                parts.append(c)
        return "\n".join(p for p in parts if p)
    return ""


def row_text(row: dict[str, Any]) -> str:
    """Flatten one training row (chat `messages`, ShareGPT `conversations`, flat system/user/answer) to text."""
    chunks: list[str] = []
    for m in row.get("messages") or []:
        if isinstance(m, dict):
            chunks.append(_content_text(m.get("content")))
    for m in row.get("conversations") or []:
        if isinstance(m, dict):
            chunks.append(str(m.get("value") or m.get("content") or ""))
    if not chunks:
        # Flat rows (actor data: system/user/answer). `text` is only a fallback: in actor rows it
        # is a short label that the full `user` prompt already contains.
        for key in ("system", "user", "prompt", "instruction", "input", "answer", "completion", "output", "response"):
            v = row.get(key)
            if isinstance(v, str):
                chunks.append(v)
    if not chunks and isinstance(row.get("text"), str):
        chunks.append(row["text"])
    return "\n".join(c.strip() for c in chunks if c and c.strip())


def iter_rows(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def build_calibration(inputs: list[pathlib.Path], out: pathlib.Path, *, max_rows: int = 4000,
                      seed: int = 0) -> dict[str, Any]:
    texts: list[str] = []
    skipped_eval_rows = 0
    for path in inputs:
        if is_eval_path(path):
            raise ValueError(f"refusing calibration input under an {EVAL_MARKER} tree: {path}")
        for row in iter_rows(path):
            if row.get("EVAL_ONLY"):
                skipped_eval_rows += 1
                continue
            t = row_text(row)
            if t:
                texts.append(t)
    if not texts:
        raise ValueError("no calibration text found in the given training files")
    random.Random(seed).shuffle(texts)
    texts = texts[:max_rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    return {"rows": len(texts), "skipped_eval_rows": skipped_eval_rows, "bytes": out.stat().st_size,
            "inputs": [p.name for p in inputs]}


def find_tool(bin_dir: pathlib.Path | None, name: str) -> str:
    cands = []
    if bin_dir is not None:
        cands += [bin_dir / name, bin_dir / "bin" / name, bin_dir / "build-cpu/bin" / name, bin_dir / "build-cuda/bin" / name]
    for c in cands:
        if c.is_file():
            return str(c)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"{name} not found (looked in {bin_dir} and PATH)")


def imatrix_argv(tool: str, model: pathlib.Path, calib: pathlib.Path, out: pathlib.Path, *,
                 ctx: int = 512, chunks: int = 200, threads: int = 8, gpu_layers: int = 0) -> list[str]:
    return [tool, "-m", str(model), "-f", str(calib), "-o", str(out), "-c", str(ctx),
            "--chunks", str(chunks), "-t", str(threads), "-ngl", str(gpu_layers)]


def quantize_argv(tool: str, src: pathlib.Path, dst: pathlib.Path, quant: str, threads: int,
                  imatrix: pathlib.Path | None = None) -> list[str]:
    argv = [tool]
    if imatrix is not None:
        argv += ["--imatrix", str(imatrix)]
    return argv + [str(src), str(dst), quant, str(threads)]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_imatrix(bin_dir: pathlib.Path | None, model: pathlib.Path, calib: pathlib.Path, out: pathlib.Path, *,
                ctx: int = 512, chunks: int = 200, threads: int = 8, gpu_layers: int = 0) -> dict[str, Any]:
    if is_eval_path(calib):
        raise ValueError(f"refusing calibration text under an {EVAL_MARKER} tree: {calib}")
    tool = find_tool(bin_dir, "llama-imatrix")
    subprocess.run(["nice", "-n", "19", *imatrix_argv(tool, model, calib, out, ctx=ctx, chunks=chunks,
                                                     threads=threads, gpu_layers=gpu_layers)], check=True)
    return {"file": out.name, "sha256": sha256(out), "calib_sha256": sha256(calib), "ctx": ctx, "chunks": chunks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib", help="write calibration text from training JSONL files")
    c.add_argument("inputs", nargs="+", type=pathlib.Path)
    c.add_argument("--out", type=pathlib.Path, required=True)
    c.add_argument("--max-rows", type=int, default=4000)
    c.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="compute an imatrix for an f16/bf16 GGUF")
    r.add_argument("--llama-bin", type=pathlib.Path, default=None)
    r.add_argument("--model", type=pathlib.Path, required=True)
    r.add_argument("--calib", type=pathlib.Path, required=True)
    r.add_argument("--out", type=pathlib.Path, required=True)
    r.add_argument("--ctx", type=int, default=512)
    r.add_argument("--chunks", type=int, default=200)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--gpu-layers", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "calib":
        print(json.dumps(build_calibration(a.inputs, a.out, max_rows=a.max_rows, seed=a.seed), indent=2))
    else:
        print(json.dumps(run_imatrix(a.llama_bin, a.model, a.calib, a.out, ctx=a.ctx, chunks=a.chunks,
                                     threads=a.threads, gpu_layers=a.gpu_layers), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
