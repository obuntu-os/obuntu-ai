#!/usr/bin/env python3
"""Export the Obuntu computer-use Actor (Qwen3-VL / GUI-Owl LoRA) to industry-standard GGUF + mmproj.

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/actor/export_actor.py \
        --base /root/obuntu-models/base/GUI-Owl-1.5-2B \
        --adapter ~/obuntu-models/actor/lora \
        --llama /root/obuntu-models/llama.cpp \
        --out ~/obuntu-models/release/obuntu-actor [--name obuntu-actor] [--quant Q8_0]

Produces standard GGUF files compatible with llama.cpp (`llama-server`), Ollama, LM Studio, and Obuntu Pilot:
  - <name>-<quant>.gguf          quantised language model weights (Q8_0 recommended for 2B grounding accuracy)
  - <name>-mmproj-f16.gguf       vision encoder + multimodal projector weights (f16)
  - export.json                  file sizes, SHA-256 checksums, serving profile
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(base: str, adapter: str, out: pathlib.Path, text_only: bool = False) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    torch.set_num_threads(4)
    model = (AutoModelForCausalLM if text_only else AutoModelForImageTextToText).from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    proc = (AutoTokenizer if text_only else AutoProcessor).from_pretrained(base)
    proc.save_pretrained(out)
    for extra in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        src = pathlib.Path(base) / extra
        if src.exists() and not (out / extra).exists():
            shutil.copy(src, out / extra)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--llama", type=pathlib.Path, required=True, help="llama.cpp checkout with convert_hf_to_gguf.py & build-cpu")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--name", default="obuntu-actor")
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--mmproj-type", choices=["f16", "bf16", "q8_0"], default="f16",
                    help="vision projector GGUF precision (q8_0 cuts mmproj size ~45%%)")
    ap.add_argument("--text-only", action="store_true",
                    help="text actor (Actor-lite, a causal LM): no vision projector is exported")
    ap.add_argument("--prune-english", action="store_true",
                    help="losslessly prune non-Latin/multilingual tokens before GGUF conversion")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--imatrix", type=pathlib.Path, default=None,
                    help="precomputed llama.cpp importance matrix to quantise with")
    ap.add_argument("--imatrix-calib", type=pathlib.Path, default=None,
                    help="training-split calibration text (make_imatrix.py calib); computes the imatrix first")
    ap.add_argument("--imatrix-chunks", type=int, default=200)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import make_imatrix
    imatrix_rep = None

    a.out.mkdir(parents=True, exist_ok=True)
    merged = a.out / "merged"
    export_src = a.out / "merged-en" if a.prune_english else merged
    f16 = a.out / f"{a.name}-f16.gguf"
    q = a.out / f"{a.name}-{a.quant}.gguf"
    mmproj = a.out / f"{a.name}-mmproj-{a.mmproj_type}.gguf"

    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(a.llama / "gguf-py"), CUDA_VISIBLE_DEVICES="")
    need_merged = (not q.exists() and not f16.exists()) or not (a.text_only or mmproj.exists())
    if need_merged and not (merged / "config.json").exists():
        merge(a.base, a.adapter, merged, a.text_only)

    prune_rep = None
    if a.prune_english and need_merged and not (export_src / "config.json").exists():
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        import prune_vocab_en
        prune_rep = prune_vocab_en.prune_checkpoint(merged, export_src)

    if not q.exists():
        if not f16.exists():
            if a.prune_english:
                sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
                import prune_vocab_en
                prune_vocab_en.convert_to_gguf(a.llama, a.base, export_src, f16, outtype="f16", mmproj=False)
            else:
                subprocess.run(
                    ["nice", "-n", "19", sys.executable, str(a.llama / "convert_hf_to_gguf.py"),
                     str(export_src), "--outtype", "f16", "--outfile", str(f16)],
                    check=True, env=env,
                )
        imat = a.imatrix
        if imat is None and a.imatrix_calib is not None:
            imat = a.out / f"{a.name}.imatrix"
            imatrix_rep = make_imatrix.run_imatrix(a.llama, f16, a.imatrix_calib, imat,
                                                   chunks=a.imatrix_chunks, threads=a.threads)
        elif imat is not None:
            imatrix_rep = {"file": imat.name, "sha256": make_imatrix.sha256(imat)}
        subprocess.run(
            ["nice", "-n", "19", *make_imatrix.quantize_argv(
                str(a.llama / "build-cpu/bin/llama-quantize"), f16, q, a.quant, a.threads, imat)],
            check=True,
        )

    if not a.text_only and not mmproj.exists():
        if a.prune_english:
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
            import prune_vocab_en
            prune_vocab_en.convert_to_gguf(a.llama, a.base, export_src, mmproj, outtype=a.mmproj_type, mmproj=True)
        else:
            subprocess.run(
                ["nice", "-n", "19", sys.executable, str(a.llama / "convert_hf_to_gguf.py"),
                 str(export_src), "--mmproj", "--outtype", a.mmproj_type, "--outfile", str(mmproj)],
                check=True, env=env,
            )

    if f16.exists() and not a.keep_f16:
        f16.unlink()
    if export_src != merged and export_src.exists() and not a.keep_merged:
        shutil.rmtree(export_src)
    if merged.exists() and not a.keep_merged:
        shutil.rmtree(merged)

    rep = {
        "name": a.name,
        "quant": a.quant,
        "english_pruned": a.prune_english,
        "export_seconds": round(time.time() - t0, 1),
        "gguf": {"file": q.name, "bytes": q.stat().st_size, "mib": round(q.stat().st_size / 2**20, 1), "sha256": sha256(q)},
        "recommended_llama_server_flags": ["--flash-attn", "on", "--ctx-size", "4096"],
    }
    if not a.text_only:
        rep["mmproj_type"] = a.mmproj_type
        rep["mmproj"] = {"file": mmproj.name, "bytes": mmproj.stat().st_size, "mib": round(mmproj.stat().st_size / 2**20, 1), "sha256": sha256(mmproj)}
        rep["recommended_image_long_edge_px"] = 1536
    if prune_rep is not None:
        rep["vocab_prune"] = prune_rep
    if imatrix_rep is not None:
        rep["imatrix"] = imatrix_rep
    (a.out / "export.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
