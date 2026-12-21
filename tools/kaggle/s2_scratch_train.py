#!/usr/bin/env python3
"""100% From-Scratch MIT Obuntu S2 JSON Task Planner (`obuntu-s2-scratch`).

Zero third-party pretrained weights. Builds a standard HF `LlamaForCausalLM`
(~135M parameters, 16-layer GQA SwiGLU RoPE, 16,384-token custom English+JSON
BPE tokenizer) so `llama.cpp/convert_hf_to_gguf.py` exports it directly to
industry-standard `obuntu-s2-scratch-Q4_K_M.gguf` (~85 MB, runs fast on any CPU).

Stage 1 (Pretraining from random init):
  - `HuggingFaceFW/fineweb-edu` (ODC-By 1.0) + permissive JSON/tool-use sequences
Stage 2 (Structured Obuntu Planner SFT):
  - Permissive tool-calling & multi-step planning corpora (`ToolACE` Apache-2.0,
    `Glaive Function Calling v2` Apache-2.0, plus Obuntu JSON plan templates).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time


def _sharded_pretrain(manifest: str, out_dir: pathlib.Path) -> int:
    """Opt-in (OBUNTU_S2_SHARDS=<manifest.json>): pre-tokenised shards + WSD + resumable sessions.

    Pretrains only; the streamed pipeline in main() is untouched and runs when the env var is unset.
    See tools/training/scratch/s2_sharded_pretrain.py. The scratch modules are found via
    OBUNTU_S2_SCRATCH_DIR, this repo checkout, or next to the manifest (copy them into the shard dataset).
    """
    here, mdir = pathlib.Path(__file__).resolve().parent, pathlib.Path(manifest).resolve().parent
    for d in (os.environ.get("OBUNTU_S2_SCRATCH_DIR"), here.parent / "training" / "scratch", mdir):
        if d and (pathlib.Path(d) / "s2_sharded_pretrain.py").exists():
            sys.path.insert(0, str(d))
            break
    else:
        raise SystemExit("s2_sharded_pretrain.py not found; set OBUNTU_S2_SCRATCH_DIR")
    import s2_sharded_pretrain
    return s2_sharded_pretrain.run(manifest, out_dir)


def main() -> int:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46", "datasets>=2.18,<4.0", "tokenizers>=0.20"],
        check=True,
    )
    import torch
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    work = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    out_dir = work / "obuntu-s2-scratch"
    out_dir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("OBUNTU_S2_SHARDS"):
        return _sharded_pretrain(os.environ["OBUNTU_S2_SHARDS"], out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if n_gpus > 0 else "cpu"
    print(f"Device: {gpu_name} (n_gpus={n_gpus}) | AMP={amp_dtype}", flush=True)

    n_pretrain_docs = int(os.environ.get("OBUNTU_S2_PRETRAIN_DOCS", "45000"))
    n_tool_rows = int(os.environ.get("OBUNTU_S2_TOOL_ROWS", "20000"))
    seq_len = int(os.environ.get("OBUNTU_S2_SEQ_LEN", "512"))
    bs = int(os.environ.get("OBUNTU_S2_BS", str(16 * max(1, n_gpus))))
    pretrain_steps = int(os.environ.get("OBUNTU_S2_PRETRAIN_STEPS", "3500"))
    sft_steps = int(os.environ.get("OBUNTU_S2_SFT_STEPS", "1200"))

    print(f"Streaming FineWeb-Edu ({n_pretrain_docs} docs) + ToolACE ({n_tool_rows} rows)...", flush=True)
    fw_texts: list[str] = []
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds_fw:
        t = str(row.get("text") or "").strip()
        if len(t) >= 200:
            fw_texts.append(t[:4000])
        if len(fw_texts) >= n_pretrain_docs:
            break

    sft_texts: list[str] = []
    try:
        ds_tool = load_dataset("Team-ACE/ToolACE", split="train", streaming=True)
        for row in ds_tool:
            sys_p = str(row.get("system") or "").strip()
            convs = row.get("conversations") or []
            if not convs:
                continue
            parts = [f"<|system|>\n{sys_p[:1000]}"]
            for turn in convs:
                role = str(turn.get("from") or turn.get("role") or "user")
                val = str(turn.get("value") or turn.get("content") or "").strip()
                parts.append(f"<|{role}|>\n{val[:1200]}")
            sft_texts.append("\n".join(parts) + "<|eos|>")
            if len(sft_texts) >= n_tool_rows:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"ToolACE skipped: {exc}", flush=True)

    # Synthetic Obuntu JSON planner trajectories (MIT, zero private data)
    rng = random.Random(42)
    apps = ["Firefox", "Files", "Terminal", "Settings", "Calculator", "LibreOffice Writer", "System Monitor"]
    actions = ["open_app", "focus_window", "click", "type_text", "hotkey", "ask_confirm", "done"]
    for _ in range(4000):
        app = rng.choice(apps)
        ask = rng.random() < 0.2
        plan = {
            "goal": f"Open {app} and perform desktop action",
            "ask_before_acting": ask,
            "steps": [
                {"action": "open_app", "target": app},
                {"action": rng.choice(actions[:5]), "target": f"{app} toolbar"},
                {"action": "done"},
            ],
        }
        sft_texts.append(
            f"<|system|>\nYou are Obuntu S2 Planner. Output valid JSON plan only.\n"
            f"<|user|>\n{plan['goal']}\n<|assistant|>\n{json.dumps(plan)}<|eos|>"
        )

    print(f"Loaded pretrain_docs={len(fw_texts)}, sft_rows={len(sft_texts)}", flush=True)

    # 1. Train 100% from-scratch 16,384-token ByteLevel BPE tokenizer
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
    trainer = trainers.BpeTrainer(vocab_size=16384, min_frequency=2, special_tokens=specials)
    tok.train_from_iterator(fw_texts[:15000] + sft_texts[:8000], trainer=trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>", unk_token="<|unk|>",
    )

    # 2. Initialize 100% from-scratch ~135M LlamaForCausalLM (native GGUF compatible!)
    cfg = LlamaConfig(
        vocab_size=16384,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=16,
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=hf_tok.bos_token_id,
        eos_token_id=hf_tok.eos_token_id,
        pad_token_id=hf_tok.pad_token_id,
    )
    model = LlamaForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Obuntu S2 100% from-scratch Llama params: {n_params / 1e6:.2f}M", flush=True)
    if n_gpus > 1:
        model = torch.nn.DataParallel(model)

    def pack_tokens(texts: list[str], cap_tokens: int) -> torch.Tensor:
        ids: list[int] = []
        eos_id = hf_tok.eos_token_id
        for t in texts:
            ids.extend(hf_tok.encode(t, add_special_tokens=False))
            ids.append(eos_id)
            if len(ids) >= cap_tokens:
                break
        n_blk = len(ids) // seq_len
        return torch.tensor(ids[: n_blk * seq_len], dtype=torch.long).view(n_blk, seq_len)

    pt_blocks = pack_tokens(fw_texts, cap_tokens=30_000_000)
    sft_blocks = pack_tokens(sft_texts, cap_tokens=10_000_000)
    print(f"Packed blocks: pretrain={tuple(pt_blocks.shape)}, sft={tuple(sft_blocks.shape)}", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    t0 = time.time()

    def train_stage(name: str, blocks: torch.Tensor, steps: int, lr: float):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
        warmup = max(50, int(steps * 0.06))
        model.train()
        n_b = blocks.shape[0]
        acc_loss = 0.0
        for st in range(1, steps + 1):
            cur_lr = lr * st / warmup if st < warmup else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps - warmup))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            idx = torch.randint(0, n_b, (bs,))
            x = blocks[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(input_ids=x, labels=x)
                loss = out.loss.mean()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            acc_loss += float(loss.detach())
            if st % 250 == 0 or st == steps:
                print(json.dumps({"stage": name, "step": st, "of": steps, "loss": round(acc_loss / 250.0, 4), "min": round((time.time() - t0) / 60.0, 1)}), flush=True)
                acc_loss = 0.0

    train_stage("pretrain", pt_blocks, pretrain_steps, lr=6e-4)
    train_stage("sft", sft_blocks, sft_steps, lr=2e-4)

    raw_mod = model.module if hasattr(model, "module") else model
    raw_mod.eval().cpu()
    hf_dir = out_dir / "hf"
    raw_mod.save_pretrained(hf_dir)
    hf_tok.save_pretrained(hf_dir)
    meta = {
        "name": "obuntu-s2-scratch",
        "from_scratch": True,
        "license": "MIT",
        "params": n_params,
        "vocab_size": 16384,
        "pretrain_tokens": int(pt_blocks.numel()),
        "sft_tokens": int(sft_blocks.numel()),
        "train_minutes": round((time.time() - t0) / 60.0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
