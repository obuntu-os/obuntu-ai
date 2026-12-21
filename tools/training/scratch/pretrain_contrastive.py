#!/usr/bin/env python3
"""Contrastive sentence-embedding pretraining for from-scratch obuntu-enc (SimCSE + adjacent + intent pairs).

Sharpens general English semantic similarity on top of an MLM-pretrained obuntu-enc checkpoint using
100% permissive local sources (FineWeb-Edu ODC-By 1.0, GOV.UK UK OGL v3.0, and decontaminated S1
training intent paraphrases) with strict EVAL_ONLY decontamination.

Outputs a drop-in obuntu-enc.pt checkpoint compatible with train_s1_scratch.py.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "datasets"))

import decontam  # noqa: E402
import train_s1 as T  # noqa: E402
from model import EncConfig, Encoder, mean_pool  # noqa: E402
from gpu_meter import RunningMean, fused_adamw_kwargs  # noqa: E402

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """Symmetric Multiple-Negatives Ranking (InfoNCE) loss on L2-normalized embeddings."""
    a = F.normalize(z1.float(), p=2, dim=-1)
    b = F.normalize(z2.float(), p=2, dim=-1)
    logits = (a @ b.t()) / tau
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def _clean_sent(s: str) -> str:
    s = " ".join(s.split()).strip()
    return s


def _extract_pairs_from_text(text: str, dc: decontam.Decontaminator, out: list[tuple[str, str]], limit: int) -> None:
    if len(out) >= limit:
        return
    sents = [_clean_sent(x) for x in SENT_SPLIT.split(text)]
    sents = [s for s in sents if 24 <= len(s) <= 220 and dc.keep({"text": s})]
    for i in range(len(sents) - 1):
        if len(out) >= limit:
            return
        # Mix of SimCSE (identical sentence with independent dropout) and adjacent-sentence semantic pairs
        if i % 2 == 0:
            out.append((sents[i], sents[i]))
        else:
            out.append((sents[i], sents[i + 1]))


def load_corpus_pairs(
    raw_dir: pathlib.Path | None,
    uk_dir: pathlib.Path | None,
    dc: decontam.Decontaminator,
    max_pairs: int,
    rng: random.Random,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if uk_dir and uk_dir.exists():
        gov = uk_dir / "govuk.jsonl"
        if gov.exists():
            uk_limit = max_pairs // 3
            with gov.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(pairs) >= uk_limit:
                        break
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    txt = row.get("text") or row.get("body") or ""
                    if txt:
                        _extract_pairs_from_text(txt, dc, pairs, uk_limit)
    if raw_dir and raw_dir.exists() and len(pairs) < max_pairs:
        try:
            import pyarrow.parquet as pq
            for pf in sorted(raw_dir.glob("*.parquet")):
                if len(pairs) >= max_pairs:
                    break
                table = pq.ParquetFile(pf)
                for batch in table.iter_batches(batch_size=512, columns=["text"]):
                    for val in batch.column(0).to_pylist():
                        if val:
                            _extract_pairs_from_text(str(val), dc, pairs, max_pairs)
                        if len(pairs) >= max_pairs:
                            break
                    if len(pairs) >= max_pairs:
                        break
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"warn": f"parquet read skipped: {exc}"}), flush=True)
    rng.shuffle(pairs)
    return pairs


def load_intent_pairs(
    s1_data: pathlib.Path | None,
    dc: decontam.Decontaminator,
) -> list[tuple[str, str]]:
    if not s1_data or not s1_data.exists():
        return []
    decontam.guard_paths([s1_data])
    ex, _, _ = T.load_examples(s1_data)
    by_intent: dict[str, list[str]] = {}
    for r in ex["train"]:
        if r.get("route") != "act":
            continue
        intent = r.get("intent") or ""
        txt = _clean_sent(r.get("text") or "")
        if not intent or intent == "none" or not txt:
            continue
        if not dc.keep({"text": txt}):
            continue
        by_intent.setdefault(intent, []).append(txt)
    pairs: list[tuple[str, str]] = []
    for intent, texts in by_intent.items():
        uniq = list(dict.fromkeys(texts))
        if len(uniq) < 2:
            continue
        # Ring + stride pairs so every phrasing pairs with distinct phrasings of the same intent
        for i, a in enumerate(uniq):
            pairs.append((a, uniq[(i + 1) % len(uniq)]))
            if len(uniq) >= 4:
                pairs.append((a, uniq[(i + len(uniq) // 2) % len(uniq)]))
    return pairs


def hf_tokenizer(path: pathlib.Path):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc", type=pathlib.Path, required=True, help="Input MLM-pretrained obuntu-enc.pt")
    ap.add_argument("--tokenizer", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output obuntu-enc.pt path")
    ap.add_argument("--raw-dir", type=pathlib.Path, default=None, help="Parquet corpus dir (e.g. FineWeb-Edu)")
    ap.add_argument("--uk-dir", type=pathlib.Path, default=None, help="UK corpus dir (govuk.jsonl)")
    ap.add_argument("--s1-data", type=pathlib.Path, default=None, help="S1 train data dir for intent paraphrase pairs")
    ap.add_argument("--heldout", type=pathlib.Path, action="append", required=True, help="EVAL_ONLY folder(s)")
    ap.add_argument("--max-corpus-pairs", type=int, default=120000)
    ap.add_argument("--intent-ratio", type=float, default=0.35, help="Fraction of batch drawn from intent paraphrase pairs")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = T.pick_device(a.device)

    for h in a.heldout:
        if not (h / decontam.MARKER).exists():
            raise SystemExit(f"{h} is not an EVAL_ONLY folder")
    dc = decontam.Decontaminator(a.heldout)

    corpus_pairs = load_corpus_pairs(a.raw_dir, a.uk_dir, dc, a.max_corpus_pairs, rng)
    intent_pairs = load_intent_pairs(a.s1_data, dc)
    if not corpus_pairs and not intent_pairs:
        raise SystemExit("No contrastive pairs loaded")
    print(json.dumps({"corpus_pairs": len(corpus_pairs), "intent_pairs": len(intent_pairs)}), flush=True)

    st = torch.load(a.enc, map_location="cpu", weights_only=False)
    cfg = EncConfig(**st["config"])
    enc = Encoder(cfg).to(device)
    enc.load_state_dict(st["encoder"])
    tok = hf_tokenizer(a.tokenizer)

    opt = torch.optim.AdamW(enc.parameters(), lr=a.lr, weight_decay=0.01,
                            **fused_adamw_kwargs(enc.parameters()))
    warmup = max(50, a.steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, a.steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    n_int = int(round(a.bs * a.intent_ratio)) if intent_pairs else 0
    if not corpus_pairs:
        n_int = a.bs
    n_corp = a.bs - n_int

    enc.train()
    t0 = time.time()
    ci = ii = 0
    loss_acc = RunningMean()    # GPU-side sum of per-step losses; read back only at the log step
    for step in range(1, a.steps + 1):
        batch: list[tuple[str, str]] = []
        if n_corp > 0:
            if ci + n_corp > len(corpus_pairs):
                rng.shuffle(corpus_pairs)
                ci = 0
            batch.extend(corpus_pairs[ci:ci + n_corp])
            ci += n_corp
        if n_int > 0:
            if ii + n_int > len(intent_pairs):
                rng.shuffle(intent_pairs)
                ii = 0
            batch.extend(intent_pairs[ii:ii + n_int])
            ii += n_int

        s1 = [p[0] for p in batch]
        s2 = [p[1] for p in batch]
        e1 = tok(s1, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
        e2 = tok(s2, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
        pin = (lambda t: t.pin_memory()) if device.type == "cuda" else (lambda t: t)   # pinned -> truly async copy
        id1, m1 = (pin(e1[k]).to(device, non_blocking=True) for k in ("input_ids", "attention_mask"))
        id2, m2 = (pin(e2[k]).to(device, non_blocking=True) for k in ("input_ids", "attention_mask"))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            z1 = mean_pool(enc(id1, m1), m1)
            z2 = mean_pool(enc(id2, m2), m2)
            loss = info_nce_loss(z1, z2, tau=a.tau)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
        sched.step()
        loss_acc.update(loss.detach())

        if step % 250 == 0 or step == a.steps:
            print(json.dumps({
                "step": step,
                "loss": round(loss_acc.pop(), 4),
                "lr": round(sched.get_last_lr()[0], 7),
                "elapsed_s": round(time.time() - t0, 1),
            }), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out_st = dict(st)
    out_st["encoder"] = {k: v.detach().cpu() for k, v in enc.state_dict().items()}
    out_st["contrastive_steps"] = a.steps
    out_st["contrastive_seconds"] = round(time.time() - t0, 1)
    torch.save(out_st, a.out)
    print(json.dumps({"saved": str(a.out), "seconds": out_st["contrastive_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
    try:
        import heavy_guard
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
