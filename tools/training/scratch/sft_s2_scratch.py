#!/usr/bin/env python3
"""Planner SFT for an S2-scratch pretrain (s2_sharded_pretrain.py output), plain or Engram.

    sft_s2_scratch.py PRETRAIN_DIR TRAIN_JSONL OUT_DIR [--epochs 3] [--lr 2e-4] [--bs 32] [--seq-len 1024]

PRETRAIN_DIR holds either `hf-pretrained/` (plain) or `hf-backbone/` + `engram.pt` (Engram). OUT_DIR gets the
same layout back, so tools/llamacpp/engram/convert_engram_gguf.py (Engram) or llama.cpp's convert_hf_to_gguf.py
(plain) exports it unchanged.

Rows are the S2 mix (`{"messages": [system, user, assistant], "source": ...}`, e.g. build_s2_mix.py output).
The planner system prompt is about 630 tokens with the 16k scratch tokenizer, longer than the 512-token
pretraining window, so it is dropped: the model is trained on

    <|user|>\\n{user}\\n<|assistant|>\\n{assistant}<|eos|>

with the loss on the assistant part only, and the saved tokenizer carries a chat template that renders exactly
that. It has no system turn: send the goal as the only message (llama.cpp would otherwise fold a system message
into the user turn, which the model never saw).
Rows whose system prompt is not a planner prompt (tool-calling sources such as glaive, toolace) are skipped, as
are rows longer than --seq-len. Pretraining joined documents with <|eos|> and no <|bos|>, so none is added.

The Engram table is trained with the pretrain's sparse Adam (engram.TableAdam) at lr x the pretrain's lr_mult;
everything else with AdamW. Never point TRAIN_JSONL at an evaluation set (a directory with an .EVAL_ONLY marker
is refused).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PLANNER_MARK = "You plan tasks for Obuntu Pilot"
SKIP_SOURCES = frozenset({"glaive", "toolace"})
CHAT_TEMPLATE = ("{%- for m in messages -%}"
                 "{%- if m['role'] == 'user' -%}{{ '<|user|>\\n' + m['content'] + '\\n' }}"
                 "{%- elif m['role'] == 'assistant' -%}{{ '<|assistant|>\\n' + m['content'] + '<|eos|>' }}"
                 "{%- endif -%}{%- endfor -%}"
                 "{%- if add_generation_prompt -%}{{ '<|assistant|>\\n' }}{%- endif -%}")


def eval_only(path: pathlib.Path) -> bool:
    return any((p / ".EVAL_ONLY").exists() for p in (path.resolve().parent, *path.resolve().parents))


def keep_row(row: dict) -> bool:
    m = row.get("messages") or []
    if len(m) < 3 or m[1].get("role") != "user" or m[2].get("role") != "assistant":
        return False
    if row.get("source") in SKIP_SOURCES:
        return False
    return m[0].get("role") == "system" and PLANNER_MARK in m[0].get("content", "")


def encode_row(tok, row: dict) -> tuple[list[int], int]:
    """(ids, n_prompt): the prompt is masked out of the loss."""
    m = row["messages"]
    prompt = tok(f"<|user|>\n{m[1]['content']}\n<|assistant|>\n", add_special_tokens=False)["input_ids"]
    answer = tok(m[2]["content"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return prompt + answer, len(prompt)


def batches(examples: list[tuple[list[int], int]], bs: int, seed: int):
    """Length-bucketed batches in a shuffled order: similar lengths together, so little padding."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    groups = [order[i:i + bs] for i in range(0, len(order), bs)]
    random.Random(seed).shuffle(groups)
    return groups


def micro_rows(n_rows: int, width: int, max_tokens: int) -> list[slice]:
    """Split a padded [n_rows, width] batch into row slices of at most max_tokens tokens (at least one row each)."""
    per = max(1, max_tokens // max(1, width))
    return [slice(i, min(n_rows, i + per)) for i in range(0, n_rows, per)]


def load_model(pre: pathlib.Path, host_table: bool = False):
    """(model, engram_meta | None) from an s2_sharded_pretrain.py output dir."""
    import torch
    from transformers import LlamaForCausalLM
    if (pre / "engram.pt").is_file():
        import engram as E
        lm = LlamaForCausalLM.from_pretrained(pre / "hf-backbone", dtype=torch.float32)
        ck = torch.load(pre / "engram.pt", map_location="cpu", weights_only=False)
        model = E.EngramLlama(lm, E.EngramConfig.from_dict(ck["config"]), host_table=host_table)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        bad = [k for k in missing if not k.startswith("lm.")]
        if bad or unexpected:
            raise SystemExit(f"engram.pt does not match: missing={bad}, unexpected={unexpected}")
        meta = json.loads((pre / "pretrain_metrics.json").read_text()).get("engram", {}) \
            if (pre / "pretrain_metrics.json").is_file() else {}
        return model, {"config": ck["config"], "ffn": ck["ffn"], "lr_mult": float(meta.get("lr_mult", 5.0))}
    hf = pre / "hf-pretrained" if (pre / "hf-pretrained").is_dir() else pre
    return LlamaForCausalLM.from_pretrained(hf, dtype=torch.float32), None


def tokenizer_dir(pre: pathlib.Path) -> pathlib.Path:
    for d in (pre / "hf-backbone", pre / "hf-pretrained", pre):
        if (d / "tokenizer.json").is_file():
            return d
    raise SystemExit(f"no tokenizer.json under {pre}")


def run(a) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import PreTrainedTokenizerFast

    if eval_only(a.train):
        raise SystemExit(f"{a.train} is under an .EVAL_ONLY marker: evaluation data is never trained on")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(a.pretrained))
    rows = [json.loads(ln) for ln in a.train.read_text().splitlines() if ln.strip()]
    kept = [r for r in rows if keep_row(r)]
    if a.limit:
        kept = kept[:a.limit]
    examples = [encode_row(tok, r) for r in kept]
    too_long = sum(len(ids) > a.seq_len for ids, _ in examples)
    examples = [e for e in examples if len(e[0]) <= a.seq_len]
    if not examples:
        raise SystemExit("no training rows left")
    print(json.dumps({"rows": len(rows), "planner_rows": len(kept), "too_long": too_long, "train": len(examples),
                      "tokens": sum(len(i) for i, _ in examples)}), flush=True)

    model, emeta = load_model(a.pretrained, a.host_table)
    model.to(dev).train()
    tab = None
    if emeta:
        import engram as E
        dense = model.dense_parameters()
        tab = E.TableAdam(model)
    else:
        dense = list(model.parameters())
    fused = {"fused": True} if dev.type == "cuda" else {}
    opt = torch.optim.AdamW(dense, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), **fused)
    bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8   # T4 (7.5): bf16 is emulated, slow
    steps_per_epoch = math.ceil(len(examples) / a.bs)
    total = steps_per_epoch * a.epochs
    warm = max(20, int(0.05 * total))
    pad = tok.pad_token_id
    step, t0, log_loss, log_n = 0, time.time(), 0.0, 0
    for ep in range(a.epochs):
        for group in batches(examples, a.bs, a.seed + ep):
            width = max(len(examples[i][0]) for i in group)
            x = torch.full((len(group), width), pad, dtype=torch.long)
            y = torch.full((len(group), width), -100, dtype=torch.long)
            for j, i in enumerate(group):
                ids, n_prompt = examples[i]
                x[j, :len(ids)] = torch.tensor(ids)
                y[j, n_prompt:len(ids)] = torch.tensor(ids[n_prompt:])
            lr = a.lr * min(1.0, (step + 1) / warm) * (
                1.0 if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            if tab:
                tab.zero_grad()
            # micro-batches of at most --max-tokens, summed: the same gradient as the whole batch at once
            n_tok = int((y[:, 1:] != -100).sum())
            loss = 0.0
            for rows in micro_rows(len(group), width, a.max_tokens):
                xm, ym = x[rows].to(dev), y[rows].to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(input_ids=xm[:, :-1]).logits
                part = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ym[:, 1:].reshape(-1),
                                       ignore_index=-100, reduction="sum") / max(1, n_tok)
                part.backward()
                loss += float(part.detach())
                del logits, part
            torch.nn.utils.clip_grad_norm_(dense, 1.0)
            opt.step()
            if tab:
                tab.step(lr * emeta["lr_mult"])
            step += 1
            log_loss, log_n = log_loss + loss, log_n + 1
            if step % 50 == 0 or step == total:
                print(json.dumps({"step": step, "of": total, "epoch": ep, "lr": round(lr, 7),
                                  "loss": round(log_loss / log_n, 4), "min": round((time.time() - t0) / 60, 1)}),
                      flush=True)
                log_loss, log_n = 0.0, 0

    model.eval().cpu()
    a.out.mkdir(parents=True, exist_ok=True)
    tok.chat_template = CHAT_TEMPLATE
    tok.add_bos_token = False
    if emeta:
        hf = a.out / "hf-backbone"
        model.lm.save_pretrained(hf)
        torch.save({"config": emeta["config"], "ffn": emeta["ffn"],
                    "state_dict": {k: v for k, v in model.state_dict().items() if not k.startswith("lm.")}},
                   a.out / "engram.pt")
    else:
        hf = a.out / "hf-pretrained"
        model.save_pretrained(hf)
    tok.save_pretrained(hf)
    meta = {"name": "obuntu-s2-scratch-sft", "from": str(a.pretrained), "train_rows": len(examples),
            "skipped_too_long": too_long, "epochs": a.epochs, "steps": step, "lr": a.lr, "bs": a.bs,
            "seq_len": a.seq_len, "max_tokens": a.max_tokens, "seed": a.seed, "engram": bool(emeta), "host_table": a.host_table,
            "minutes": round((time.time() - t0) / 60, 1)}
    (a.out / "sft_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("SFT DONE:", json.dumps(meta), flush=True)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pretrained", type=pathlib.Path)
    ap.add_argument("train", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="tokens per micro-batch; a batch is split and its gradients summed (memory, not math)")
    ap.add_argument("--host-table", action="store_true",
                    help="keep the Engram table and its Adam moments in host RAM (engram.HostTable, the same lazy Adam):"
                         " about 1.4 GB less GPU memory at the S2-scratch shape")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N planner rows only (smoke tests)")
    ap.add_argument("--device", default="cuda")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
