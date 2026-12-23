#!/usr/bin/env python3
"""Write a Llama + Engram GGUF that the patched llama.cpp (engram-llama.patch) runs.

    convert_engram_gguf.py --backbone DIR/hf-backbone --engram DIR/engram.pt --llama-src LLAMA_CPP_DIR \\
        --out model-f16.gguf [--outtype f16|f32] [--quantize Q4_K_M [--table-type q4_0]]

Two steps. llama.cpp's own convert_hf_to_gguf.py converts the HF Llama backbone unchanged; then this script copies
that GGUF and adds the Engram part in the layout llama.cpp's deepseek41 Engram uses, with one residual stream:

    <arch>.ple.layers, ple.ngram_size, ple.heads_per_ngram, embedding_length_per_layer_input,
    ple.layer_multipliers, ple.head_offsets, ple.head_vocab_sizes (u64), engram.pad_token_id, engram.token_map (i32)
    per_layer_token_embd.weight  [rows, head_dim]   the one table holding every head of every Engram layer
    blk.N.engram_kv.weight       [2*d, mem_dim]     key rows first, then value rows
    blk.N.engram_gate.weight     [d]                q_weight * k_weight (the two RMSNorm gains folded)

The hash constants are recomputed from the saved EngramConfig (tools/training/scratch/engram.py) and must equal the
buffers stored next to the weights, so a model and its GGUF can never disagree about which rows a token reads.
The table and gate are written f32; the projection follows --outtype.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / "training" / "scratch"


def engram_part(engram_pt: pathlib.Path) -> tuple[dict, dict]:
    """(metadata values, numpy tensors) from an engram.pt written by s2_sharded_pretrain / engram_experiment."""
    import numpy as np
    import torch
    sys.path.insert(0, str(SCRATCH))
    import engram as E

    blob = torch.load(engram_pt, map_location="cpu", weights_only=False)
    cfg = E.EngramConfig.from_dict(blob["config"])
    if not cfg.gate or cfg.conv_kernel:
        raise SystemExit("llama.cpp's Engram graph has a gate and no conv: need gate=True, conv_kernel=0")
    lay = cfg.layout
    sd = blob["state_dict"]
    for name, want in (("multipliers", lay.multipliers), ("primes", lay.primes), ("offsets", lay.offsets)):
        got = sd[name].tolist()
        if [list(r) for r in want] != got:
            raise SystemExit(f"engram.pt {name} disagree with the EngramConfig layout: refusing to export")
    if sd["token_map"].tolist() != list(cfg.token_map):
        raise SystemExit("engram.pt token_map disagrees with its config")
    if len(cfg.layers) * cfg.max_ngram > E.LLAMA_CPP_MAX_MULT or len(cfg.layers) * cfg.n_cols > E.LLAMA_CPP_MAX_HEADS:
        raise SystemExit("too many Engram layers/heads for llama.cpp's fixed-size hparams arrays")
    if lay.rows > 2 ** 31 - 1:
        raise SystemExit("llama.cpp row ids are int32")
    meta = {
        "layers": list(cfg.layers), "ngram_size": cfg.max_ngram, "heads": cfg.heads, "head_dim": cfg.head_dim,
        "multipliers": [m for row in lay.multipliers for m in row],
        "offsets": [o for row in lay.offsets for o in row],
        "primes": [p for row in lay.primes for p in row],
        "pad_token_id": cfg.pad_id, "token_map": list(cfg.token_map), "norm_eps": cfg.norm_eps,
        "hidden_size": cfg.hidden_size,
    }
    table = sd["table.weight"].float().numpy()
    if table.shape != (lay.rows, cfg.head_dim):
        raise SystemExit(f"table shape {table.shape} != ({lay.rows}, {cfg.head_dim})")
    tensors = {"per_layer_token_embd.weight": np.ascontiguousarray(table, dtype=np.float32)}
    for j, il in enumerate(cfg.layers):
        kv = sd[f"engram.{j}.kv.weight"].float().numpy()
        gate = (sd[f"engram.{j}.q_weight"].float() * sd[f"engram.{j}.k_weight"].float()).numpy()
        tensors[f"blk.{il}.engram_kv.weight"] = np.ascontiguousarray(kv)
        tensors[f"blk.{il}.engram_gate.weight"] = np.ascontiguousarray(gate, dtype=np.float32)
    return meta, tensors


def add_engram(src_gguf: pathlib.Path, out: pathlib.Path, meta: dict, tensors: dict, outtype: str, llama_src: pathlib.Path) -> None:
    sys.path.insert(0, str(llama_src / "gguf-py"))
    import gguf
    import numpy as np

    reader = gguf.GGUFReader(src_gguf, "r")
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if arch != "llama":
        raise SystemExit(f"the backbone converted to arch {arch!r}; the Engram patch extends 'llama' only")
    d = int(reader.fields[f"{arch}.embedding_length"].contents())
    if d != meta["hidden_size"]:
        raise SystemExit(f"backbone embedding_length {d} != Engram hidden_size {meta['hidden_size']}")
    eps = float(reader.fields[f"{arch}.attention.layer_norm_rms_epsilon"].contents())
    if abs(eps - meta["norm_eps"]) > 1e-12:
        raise SystemExit(f"llama.cpp uses the backbone RMSNorm eps ({eps}) for the Engram gate; it is {meta['norm_eps']}")
    n_vocab = len(reader.fields["tokenizer.ggml.tokens"].contents())
    if n_vocab != len(meta["token_map"]):
        raise SystemExit(f"token map has {len(meta['token_map'])} entries, the vocabulary {n_vocab}")

    w = gguf.GGUFWriter(out, arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    w.add_key_value(gguf.Keys.PerLayerEmbedding.LAYERS.format(arch=arch), meta["layers"],
                    gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_ple_ngram_size(meta["ngram_size"])
    w.add_ple_heads_per_ngram(meta["heads"])
    w.add_embedding_length_per_layer_input(meta["head_dim"])
    w.add_ple_layer_multipliers(meta["multipliers"])
    w.add_ple_head_offsets(meta["offsets"])
    w.add_ple_head_vocab_sizes(meta["primes"])
    w.add_engram_pad_token_id(meta["pad_token_id"])
    w.add_engram_token_map(meta["token_map"])

    proj_dtype = np.float16 if outtype == "f16" else np.float32
    extra = {}
    for name, arr in tensors.items():
        extra[name] = arr.astype(proj_dtype) if name.endswith("engram_kv.weight") else arr.astype(np.float32)
    for t in reader.tensors:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, arr in extra.items():
        w.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in reader.tensors:
        w.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    for arr in extra.values():
        w.write_tensor_data(arr)
    w.close()


def pre_tokenizer_id(backbone: pathlib.Path, pre: str) -> str:
    """llama.cpp tokenizer.ggml.pre for a from-scratch tokenizer, which convert_hf_to_gguf's hash table cannot know.
    'auto': a plain ByteLevel pre-tokenizer with use_regex is GPT-2's split, i.e. 'gpt-2'; anything else must be
    named explicitly so a wrong split can never be guessed silently."""
    if pre != "auto":
        return pre
    tok = json.loads((backbone / "tokenizer.json").read_text(encoding="utf-8"))
    pt = tok.get("pre_tokenizer") or {}
    if pt.get("type") == "ByteLevel" and pt.get("use_regex", True) and not tok.get("normalizer"):
        return "gpt-2"
    raise SystemExit(f"cannot infer tokenizer.ggml.pre for pre_tokenizer {pt!r}: pass --pre")


def convert_backbone(backbone: pathlib.Path, out: pathlib.Path, outtype: str, llama_src: pathlib.Path, pre: str) -> None:
    """convert_hf_to_gguf.py with get_vocab_base_pre pinned to `pre` (same approach as training/prune_vocab_en.py)."""
    import os
    helper = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/gguf-py')\n"
        "import convert_hf_to_gguf as conv\n"
        "from conversion.base import TextModel\n"
        "PRE = sys.argv[5]  # captured now: sys.argv is replaced below, before the lambda runs\n"
        "TextModel.get_vocab_base_pre = lambda self, tok: PRE\n"
        "sys.argv = ['convert_hf_to_gguf.py', sys.argv[2], '--outtype', sys.argv[4], '--outfile', sys.argv[3]]\n"
        "conv.main()\n"
    )
    subprocess.run([sys.executable, "-c", helper, str(llama_src), str(backbone), str(out), outtype, pre], check=True,
                   env={**os.environ, "PYTHONPATH": str(llama_src / "gguf-py"), "CUDA_VISIBLE_DEVICES": ""})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", type=pathlib.Path, required=True, help="HF LlamaForCausalLM dir (hf-backbone/)")
    ap.add_argument("--engram", type=pathlib.Path, help="engram.pt (required unless --plain)")
    ap.add_argument("--llama-src", type=pathlib.Path, required=True, help="llama.cpp source tree (convert_hf_to_gguf.py, gguf-py)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--outtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--pre", default="auto", help="llama.cpp tokenizer.ggml.pre (auto: ByteLevel+regex -> gpt-2)")
    ap.add_argument("--plain", action="store_true", help="write the backbone only, without Engram (regression baseline)")
    ap.add_argument("--quantize", metavar="TYPE", help="also run llama-quantize to TYPE (e.g. Q4_K_M) next to --out")
    ap.add_argument("--quantize-bin", type=pathlib.Path, help="llama-quantize binary (default: LLAMA_SRC/build/bin)")
    ap.add_argument("--table-type", default="q4_0",
                    help="type of the Engram table under --quantize (q4_0: -0.02 PPL vs Q8_0 on the trained proxy, "
                         "a third smaller file; 'auto' leaves llama-quantize's choice, Q8_0 for 32-wide rows)")
    a = ap.parse_args(argv)
    pre = pre_tokenizer_id(a.backbone, a.pre)
    if a.plain:
        convert_backbone(a.backbone, a.out, a.outtype, a.llama_src, pre)
        res = {"out": str(a.out), "engram_layers": [], "pre": pre}
        if a.quantize:  # no table to override: llama-quantize's own choice
            res["quantized"] = str(quantize(a.out, a.quantize, a.quantize_bin or a.llama_src / "build/bin/llama-quantize",
                                            "auto"))
        print(json.dumps(res))
        return 0
    if a.engram is None:
        ap.error("--engram is required unless --plain")
    meta, tensors = engram_part(a.engram)
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td) / "backbone.gguf"
        convert_backbone(a.backbone, base, a.outtype, a.llama_src, pre)
        add_engram(base, a.out, meta, tensors, a.outtype, a.llama_src)
    res = {"out": str(a.out), "engram_layers": meta["layers"], "table_rows": int(tensors["per_layer_token_embd.weight"].shape[0])}
    if a.quantize:
        res["quantized"] = str(quantize(a.out, a.quantize, a.quantize_bin or a.llama_src / "build/bin/llama-quantize",
                                        a.table_type))
    print(json.dumps(res))
    return 0


def quantize_argv(binary: pathlib.Path, src: pathlib.Path, dst: pathlib.Path, qtype: str, table_type: str) -> list[str]:
    argv = [str(binary)]
    if table_type != "auto":
        argv += ["--tensor-type", f"per_layer_token_embd={table_type}"]
    return argv + [str(src), str(dst), qtype]


def quantize(src: pathlib.Path, qtype: str, binary: pathlib.Path, table_type: str) -> pathlib.Path:
    dst = src.with_name(src.stem.removesuffix("-f16").removesuffix("-f32") + f"-{qtype}.gguf")
    subprocess.run(quantize_argv(binary, src, dst, qtype, table_type), check=True,
                   env={**__import__("os").environ, "LD_LIBRARY_PATH": str(binary.parent)})
    return dst


if __name__ == "__main__":
    sys.exit(main())
