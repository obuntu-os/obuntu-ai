#!/usr/bin/env python3
"""Lossless English-only vocabulary pruner for ByteLevel-BPE HF checkpoints (Qwen2/2.5/3/VL).

Drops non-Latin/CJK/Arabic/Cyrillic tokens from the tokenizer and slices the embedding (and
untied lm_head) matrices accordingly while preserving:
  - All 256 ByteLevel single-byte fallback tokens (zero <unk>, lossless UTF-8 fallback)
  - All special / added tokens (updating all token IDs in config.json & generation_config.json)
  - All ASCII, British English punctuation (£, —, …, curly quotes), Latin-1 accents, code & UI tokens
  - Full transitive BPE merge closure so every kept English/code/UI string tokenizes identically
    to the original model with mathematically identical English next-token logits.

Outputs a standard HuggingFace directory directly convertible to GGUF via llama.cpp.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Any

ALLOWED_EXTRA_CHARS = set(
    "£€¥§°±×÷©®™•·—–…‘’“”«»‹›"
    "éèêëáàâäíìîïóòôöúùûüñçýÿ"
    "ÉÈÊËÁÀÂÄÍÌÎÏÓÒÔÖÚÙÛÜÑÇÝ"
)

TOKEN_ID_CONFIG_KEYS = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "vision_token_id",
    "audio_token_id",
)


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


def _is_english_token(tok: str, u2b: dict[str, int]) -> bool:
    if len(tok) == 1 and tok in u2b:
        return True
    try:
        raw = bytes(u2b[c] for c in tok)
        decoded = raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return False
    return all((ord(ch) < 128) or (ch in ALLOWED_EXTRA_CHARS) for ch in decoded)


def _split_merge(m: Any) -> tuple[str, str]:
    if isinstance(m, (list, tuple)) and len(m) == 2:
        return str(m[0]), str(m[1])
    a, b = str(m).split(" ", 1)
    return a, b


def compute_pruned_vocab(
    tok_json: dict[str, Any],
    *,
    extra_keep_ids: set[int] | None = None,
    max_vocab: int = 0,
) -> tuple[dict[str, Any], list[int], dict[int, int]]:
    """Return (new_tok_json, old_ids_order, old_to_new_id_map)."""
    model = tok_json["model"]
    vocab: dict[str, int] = dict(model["vocab"])
    merges: list[Any] = list(model.get("merges") or [])
    added: list[dict[str, Any]] = list(tok_json.get("added_tokens") or [])
    u2b = {v: k for k, v in bytes_to_unicode().items()}

    added_by_id = {int(at["id"]): at for at in added}
    id_to_tok = {int(tid): tok for tok, tid in vocab.items()}

    # Build merge parent lookup (first merge creating token wins)
    parents: dict[str, tuple[str, str]] = {}
    merge_rank: dict[str, int] = {}
    for idx, m in enumerate(merges):
        a, b = _split_merge(m)
        ab = a + b
        if ab not in parents:
            parents[ab] = (a, b)
            merge_rank[ab] = idx

    keep_toks: set[str] = set()
    # Always keep single-byte tokens & added/special tokens
    for tok in vocab:
        if len(tok) == 1 and tok in u2b:
            keep_toks.add(tok)
    for at in added:
        if at["content"] in vocab:
            keep_toks.add(at["content"])
    if extra_keep_ids:
        for tid in extra_keep_ids:
            if tid in id_to_tok:
                keep_toks.add(id_to_tok[tid])

    en_candidates = [t for t in vocab if t not in keep_toks and _is_english_token(t, u2b)]
    if max_vocab > 0:
        en_candidates.sort(key=lambda t: merge_rank.get(t, vocab[t]))
        budget = max(0, max_vocab - len(keep_toks) - len(added))
        en_candidates = en_candidates[:budget]
    keep_toks.update(en_candidates)

    # Transitive closure over BPE merge parents
    stack = list(keep_toks)
    while stack:
        t = stack.pop()
        if t in parents:
            a, b = parents[t]
            for parent in (a, b):
                if parent in vocab and parent not in keep_toks:
                    keep_toks.add(parent)
                    stack.append(parent)

    # Preserve original relative ID order for base vocab, then added tokens not in base vocab
    kept_base = sorted(((vocab[t], t) for t in keep_toks), key=lambda x: x[0])
    extra_added = sorted(
        ((int(at["id"]), at) for at in added if at["content"] not in vocab),
        key=lambda x: x[0],
    )

    old_ids: list[int] = []
    old_to_new: dict[int, int] = {}
    new_vocab: dict[str, int] = {}
    for old_id, tok in kept_base:
        new_id = len(old_ids)
        old_ids.append(old_id)
        old_to_new[old_id] = new_id
        new_vocab[tok] = new_id

    for old_id, at in extra_added:
        new_id = len(old_ids)
        old_ids.append(old_id)
        old_to_new[old_id] = new_id

    # Keep only merges whose inputs and output are all in new_vocab
    merges_are_lists = bool(merges) and isinstance(merges[0], list)
    new_merges: list[Any] = []
    for m in merges:
        a, b = _split_merge(m)
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append([a, b] if merges_are_lists else f"{a} {b}")

    new_added = []
    for at in added:
        at2 = dict(at)
        at2["id"] = old_to_new[int(at["id"])]
        new_added.append(at2)
    new_added.sort(key=lambda x: x["id"])

    out_tj = json.loads(json.dumps(tok_json))
    out_tj["model"]["vocab"] = new_vocab
    out_tj["model"]["merges"] = new_merges
    out_tj["added_tokens"] = new_added
    return out_tj, old_ids, old_to_new


def _remap_id_field(val: Any, mapping: dict[int, int]) -> Any:
    if isinstance(val, int) and val in mapping:
        return mapping[val]
    if isinstance(val, list):
        return [mapping.get(x, x) if isinstance(x, int) else x for x in val]
    return val


def _remap_config_dict(cfg: dict[str, Any], mapping: dict[int, int], new_vocab_size: int) -> None:
    if "vocab_size" in cfg:
        cfg["vocab_size"] = new_vocab_size
    for k in TOKEN_ID_CONFIG_KEYS:
        if k in cfg and cfg[k] is not None:
            cfg[k] = _remap_id_field(cfg[k], mapping)
    for sub in ("text_config",):
        if isinstance(cfg.get(sub), dict):
            _remap_config_dict(cfg[sub], mapping, new_vocab_size)


def _collect_config_token_ids(cfg: dict[str, Any]) -> set[int]:
    ids: set[int] = set()
    for k in TOKEN_ID_CONFIG_KEYS:
        v = cfg.get(k)
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, list):
            ids.update(x for x in v if isinstance(x, int))
    if isinstance(cfg.get("text_config"), dict):
        ids |= _collect_config_token_ids(cfg["text_config"])
    return ids


def prune_checkpoint(src: pathlib.Path, dst: pathlib.Path, *, max_vocab: int = 0, pad_multiple: int = 64) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    gen_path = src / "generation_config.json"
    gen_cfg = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else None

    extra_ids = _collect_config_token_ids(cfg)
    if gen_cfg:
        extra_ids |= _collect_config_token_ids(gen_cfg)

    tj = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    old_vocab_n = len(tj["model"]["vocab"])
    new_tj, old_ids, old_to_new = compute_pruned_vocab(tj, extra_keep_ids=extra_ids, max_vocab=max_vocab)

    raw_new_n = len(old_ids)
    padded_vocab_size = ((raw_new_n + pad_multiple - 1) // pad_multiple) * pad_multiple

    # Copy non-weight files first
    for p in src.iterdir():
        if p.name.endswith(".safetensors") or p.name in (
            "model.safetensors.index.json", "tokenizer.json", "vocab.json",
            "merges.txt", "tokenizer_config.json", "config.json", "generation_config.json",
        ):
            continue
        if p.is_file():
            shutil.copy2(p, dst / p.name)

    # Write updated tokenizer files
    (dst / "tokenizer.json").write_text(json.dumps(new_tj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if (src / "vocab.json").is_file():
        (dst / "vocab.json").write_text(
            json.dumps(new_tj["model"]["vocab"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if (src / "merges.txt").is_file():
        lines = ["#version: 0.2"]
        for m in new_tj["model"]["merges"]:
            a, b = _split_merge(m)
            lines.append(f"{a} {b}")
        (dst / "merges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tc_path = src / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(tc.get("added_tokens_decoder"), dict):
            new_dec = {}
            for old_k, entry in tc["added_tokens_decoder"].items():
                oi = int(old_k)
                if oi in old_to_new:
                    new_dec[str(old_to_new[oi])] = entry
            tc["added_tokens_decoder"] = new_dec
        (dst / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _remap_config_dict(cfg, old_to_new, padded_vocab_size)
    (dst / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if gen_cfg is not None:
        _remap_config_dict(gen_cfg, old_to_new, padded_vocab_size)
        (dst / "generation_config.json").write_text(json.dumps(gen_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Slice embedding and lm_head tensors across all safetensors shards
    idx_tensor = torch.tensor(old_ids, dtype=torch.long)
    shard_files = sorted(src.glob("*.safetensors"))
    if not shard_files:
        raise SystemExit(f"No .safetensors files found in {src}")

    old_cfg_vocab = int((cfg.get("text_config") or cfg).get("vocab_size", 0))
    _ = old_cfg_vocab
    params_removed = 0
    sliced_keys: list[str] = []
    for sf in shard_files:
        tensors = load_file(str(sf), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        for k, t in tensors.items():
            if k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight"):
                old_rows, dim = t.shape
                new_t = torch.zeros((padded_vocab_size, dim), dtype=t.dtype)
                new_t[:raw_new_n] = t[idx_tensor]
                out_tensors[k] = new_t
                params_removed += (old_rows - padded_vocab_size) * dim
                sliced_keys.append(f"{k}: {old_rows}x{dim} -> {padded_vocab_size}x{dim}")
            else:
                out_tensors[k] = t
        save_file(out_tensors, str(dst / sf.name), metadata={"format": "pt"})

    idx_file = src / "model.safetensors.index.json"
    if idx_file.is_file():
        idx_json = json.loads(idx_file.read_text(encoding="utf-8"))
        total_bytes = sum((dst / sf.name).stat().st_size for sf in shard_files)
        if isinstance(idx_json.get("metadata"), dict):
            idx_json["metadata"]["total_size"] = total_bytes
        (dst / idx_file.name).write_text(json.dumps(idx_json, indent=2) + "\n", encoding="utf-8")

    return {
        "old_vocab": old_vocab_n,
        "new_vocab": len(new_tj["model"]["vocab"]),
        "new_vocab_padded": padded_vocab_size,
        "tokens_dropped": old_vocab_n - len(new_tj["model"]["vocab"]),
        "params_removed": params_removed,
        "sliced_tensors": sliced_keys,
    }


def convert_to_gguf(
    llama_dir: pathlib.Path,
    orig_model_dir: pathlib.Path | str,
    pruned_model_dir: pathlib.Path,
    outfile: pathlib.Path,
    *,
    outtype: str = "f16",
    mmproj: bool = False,
) -> str:
    """Convert an English-pruned HF checkpoint to standard GGUF using the original tokenizer.ggml.pre.

    Preserves the exact upstream BPE pre-tokenizer identifier (e.g. 'qwen2', 'qwen35') in GGUF
    metadata without modifying llama.cpp, so standard llama-server / Ollama / LM Studio load it natively.
    """
    import subprocess

    helper = (
        "import pathlib, sys\n"
        "llama = pathlib.Path(sys.argv[1])\n"
        "orig = sys.argv[2]\n"
        "pruned = sys.argv[3]\n"
        "outfile = sys.argv[4]\n"
        "outtype = sys.argv[5]\n"
        "is_mmproj = sys.argv[6] == '1'\n"
        "sys.path.insert(0, str(llama))\n"
        "sys.path.insert(0, str(llama / 'gguf-py'))\n"
        "import convert_hf_to_gguf as conv\n"
        "from conversion.base import TextModel\n"
        "from transformers import AutoTokenizer\n"
        "orig_tok = AutoTokenizer.from_pretrained(orig)\n"
        "orig_pre = TextModel.get_vocab_base_pre(None, orig_tok)\n"
        "TextModel.get_vocab_base_pre = lambda self, tok: orig_pre\n"
        "argv = ['convert_hf_to_gguf.py', pruned, '--outtype', outtype, '--outfile', outfile]\n"
        "if is_mmproj:\n"
        "    argv.insert(2, '--mmproj')\n"
        "sys.argv = argv\n"
        "conv.main()\n"
        "print('OBUNTU_ORIG_PRE=' + orig_pre)\n"
    )
    import os
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(llama_dir / "gguf-py"))
    res = subprocess.run(
        [
            "nice", "-n", "19", sys.executable, "-c", helper,
            str(llama_dir), str(orig_model_dir), str(pruned_model_dir),
            str(outfile), outtype, "1" if mmproj else "0",
        ],
        check=True, env=env, text=True, capture_output=True,
    )
    pre = ""
    for ln in res.stdout.splitlines():
        if ln.startswith("OBUNTU_ORIG_PRE="):
            pre = ln.split("=", 1)[1].strip()
    return pre


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=pathlib.Path, required=True, help="Source HuggingFace checkpoint directory")
    ap.add_argument("--dst", type=pathlib.Path, required=True, help="Destination pruned HuggingFace directory")
    ap.add_argument("--max-vocab", type=int, default=0, help="Optional cap on kept vocab size (0 = lossless English-only)")
    ap.add_argument("--pad-multiple", type=int, default=64)
    a = ap.parse_args(argv)
    rep = prune_checkpoint(a.src, a.dst, max_vocab=a.max_vocab, pad_multiple=a.pad_multiple)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
