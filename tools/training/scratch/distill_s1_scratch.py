#!/usr/bin/env python3
"""Stage-0 semantic geometry + 4-head soft-logit distillation into from-scratch obuntu-enc (17.5 MB).

Aligns the from-scratch `S1Scratch` (obuntu-enc v1, 6L x d=384, 16k BPE, random-init weights
pretrained from scratch on FineWeb-Edu/GOV.UK/Hansard) to a frozen MiniLM S1 v4 teacher ensemble
across a large, strictly decontaminated pool of real English sentences (FineWeb-Edu) plus
train-split Obuntu/public/intent-kinds/synthetic sentences:
  1. Direct cosine alignment of L2-normalized 384-d pooled embeddings (with optional projection
     when dims differ; identity when student d == teacher d == 384).
  2. In-batch relational similarity MSE: || E_s E_s^T - E_t E_t^T ||_2^2.
  3. Multi-head soft-logit KL divergence across (route, perception, job, intent).

Saves a full S1Scratch checkpoint (encoder + pre-aligned 4 heads) ready for Stage-1 supervised+KD
fine-tuning and Stage-2 balanced exact analytical RLVR in `train_s1_scratch.py --init-s1`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "datasets"))

import decontam  # noqa: E402
import gen_s1_synth  # noqa: E402
import s1_rlvr  # noqa: E402
import train_s1 as T  # noqa: E402
from gpu_meter import fused_adamw_kwargs  # noqa: E402
from model import EncConfig  # noqa: E402
from train_s1_scratch import S1Scratch, hf_tokenizer  # noqa: E402

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
WS_RE = re.compile(r"\s+")


def extract_clean_sentences(
    texts: Iterable[str],
    *,
    min_words: int = 4,
    max_words: int = 32,
    max_sentences: int = 120000,
    seed: int = 7,
) -> list[str]:
    """Extract short, clean English sentences suitable for S1 router semantic distillation."""
    rng = random.Random(seed)
    out: list[str] = []
    seen: set[str] = set()
    for doc in texts:
        if not isinstance(doc, str) or not doc:
            continue
        for raw in SENT_SPLIT_RE.split(doc):
            s = WS_RE.sub(" ", raw).strip(" \t\r\n\"'")
            if len(s) < 15 or len(s) > 200:
                continue
            words = s.split()
            if not (min_words <= len(words) <= max_words):
                continue
            # Prefer natural prose/questions/commands; skip code/tables/URLs/heavy numbers
            if sum(c.isalpha() for c in s) / len(s) < 0.72:
                continue
            if "http://" in s or "https://" in s or "```" in s or "|" in s:
                continue
            key = decontam.norm_text(s)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(s)
            if len(out) >= max_sentences:
                rng.shuffle(out)
                return out
    rng.shuffle(out)
    return out


def load_fineweb_sentences(
    parquet_paths: list[pathlib.Path],
    *,
    max_sentences: int = 120000,
    seed: int = 7,
) -> list[str]:
    """Stream short English sentences from local FineWeb-Edu parquet files (no EVAL_ONLY)."""
    import pyarrow.parquet as pq

    decontam.guard_paths(parquet_paths)

    def _doc_iter():
        for p in parquet_paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                col = pf.read_row_group(rg, columns=["text"]).column("text")
                for val in col.to_pylist():
                    if val:
                        yield val

    return extract_clean_sentences(_doc_iter(), max_sentences=max_sentences, seed=seed)


def embedding_geometry_loss(
    student_emb: torch.Tensor,
    teacher_emb: torch.Tensor,
    *,
    rel_weight: float = 2.0,
) -> tuple[torch.Tensor, float, float]:
    """Combine direct L2-normalized cosine alignment and in-batch relational similarity MSE."""
    zs = F.normalize(student_emb.float(), p=2, dim=-1)
    zt = F.normalize(teacher_emb.float(), p=2, dim=-1)
    cos_loss = (1.0 - (zs * zt).sum(dim=-1)).mean()
    sim_s = zs @ zs.t()
    sim_t = zt @ zt.t()
    rel_loss = F.mse_loss(sim_s, sim_t)
    return cos_loss + rel_weight * rel_loss, float(cos_loss.detach()), float(rel_loss.detach())


@torch.no_grad()
def teacher_forward_ensemble(
    teachers: list[T.S1],
    ids: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return averaged (route, perc, job, intent) logits and averaged normalized pooled embeddings."""
    sum_logits = None
    sum_emb = None
    for m in teachers:
        out = m.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        mf = mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mf).sum(1) / mf.sum(1).clamp(min=1e-6)
        logits = (m.route(pooled), m.perc(pooled), m.job(pooled), m.intent(pooled))
        emb_n = F.normalize(pooled.float(), p=2, dim=-1)
        if sum_logits is None:
            sum_logits = [t.float() for t in logits]
            sum_emb = emb_n
        else:
            for k in range(4):
                sum_logits[k].add_(logits[k].float())
            sum_emb.add_(emb_n)
    assert sum_logits is not None and sum_emb is not None
    inv = 1.0 / len(teachers)
    avg_logits = tuple(t * inv for t in sum_logits)
    avg_emb = F.normalize(sum_emb * inv, p=2, dim=-1)
    return avg_logits, avg_emb  # type: ignore[return-value]


def decontaminate_texts(
    pool: Iterable[str],
    heldout: list[pathlib.Path],
    *,
    jaccard_thresh: float = 0.72,
) -> tuple[list[str], int]:
    """Deduplicate and filter candidate texts against all EVAL_ONLY held-out directories."""
    filt = gen_s1_synth.StrictDecontam(heldout, jaccard_thresh=jaccard_thresh)
    seen: set[str] = set()
    texts: list[str] = []
    dropped = 0
    for t in pool:
        n = decontam.norm_text(t)
        if not n or n in seen:
            continue
        if filt.hit(t) is not None:
            dropped += 1
            continue
        seen.add(n)
        texts.append(t)
    return texts, dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v3-data"))
    ap.add_argument("--enc", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/enc/obuntu-enc.pt"))
    ap.add_argument("--tokenizer", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/tokenizer.json"))
    ap.add_argument("--teacher-base", required=True, help="HF MiniLM base path")
    ap.add_argument("--teacher-ckpt", type=pathlib.Path, action="append", required=True,
                    help="Trained MiniLM S1 model.pt checkpoint(s) for ensemble distillation")
    ap.add_argument("--fineweb", type=pathlib.Path, action="append", default=[],
                    help="Local FineWeb-Edu parquet file(s) for unlabeled semantic alignment")
    ap.add_argument("--max-fineweb", type=int, default=100000)
    ap.add_argument("--intent-kinds", type=pathlib.Path, default=None)
    ap.add_argument("--extra-data", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--heldout", type=pathlib.Path, action="append", required=True)
    ap.add_argument("--corpus-cache", type=pathlib.Path, default=None,
                    help="Optional jsonl path to save/load the decontaminated Stage-0 text pool")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--emb-weight", type=float, default=2.0)
    ap.add_argument("--rel-weight", type=float, default=2.0)
    ap.add_argument("--jaccard", type=float, default=0.72)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = T.pick_device(a.device)
    decontam.guard_paths([a.data, *a.fineweb, *a.extra_data])
    for h in a.heldout:
        if not (h / decontam.MARKER).exists():
            raise SystemExit(f"{h} is not an EVAL_ONLY folder")

    ex, intents, _ = T.load_examples(a.data)

    # Build or load Stage-0 text pool, always enforcing current held-out decontamination
    if a.corpus_cache and a.corpus_cache.exists():
        cached = [json.loads(ln)["text"] for ln in a.corpus_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts, dropped = decontaminate_texts(cached, a.heldout, jaccard_thresh=a.jaccard)
        print(json.dumps({"stage0_corpus": "loaded_cache", "rows": len(texts), "dropped": dropped}), flush=True)
    else:
        pool: list[str] = [r["text"] for r in ex["train"]]
        if a.intent_kinds:
            import gen_intent_kinds as IK
            pool.extend(r["text"] for r in IK.s1_rows(IK.load_train(a.intent_kinds), intents))
        for ep in a.extra_data:
            pool.extend(r["text"] for r in T.read_jsonl(ep))
        if a.fineweb:
            fw = load_fineweb_sentences(a.fineweb, max_sentences=a.max_fineweb, seed=a.seed)
            pool.extend(fw)
        texts, dropped = decontaminate_texts(pool, a.heldout, jaccard_thresh=a.jaccard)
        print(json.dumps({"stage0_corpus": "built", "rows": len(texts), "dropped": dropped}), flush=True)
        if a.corpus_cache and texts:
            a.corpus_cache.parent.mkdir(parents=True, exist_ok=True)
            with a.corpus_cache.open("w", encoding="utf-8") as fh:
                for t in texts:
                    fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    if not texts:
        raise SystemExit("Stage-0 distillation corpus is empty after decontamination; aborting")

    # Load frozen MiniLM v4 teacher ensemble
    from transformers import AutoTokenizer
    t_tok = AutoTokenizer.from_pretrained(a.teacher_base)
    teachers: list[T.S1] = []
    for ckpt in a.teacher_ckpt:
        tm = T.S1(a.teacher_base, len(intents)).to(device)
        tm.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        tm.eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        teachers.append(tm)

    # Load from-scratch obuntu-enc student
    st_enc = torch.load(a.enc, map_location="cpu", weights_only=False)
    cfg = EncConfig(**st_enc["config"])
    student = S1Scratch(cfg, len(intents)).to(device)
    student.enc.load_state_dict(st_enc["encoder"])
    s_tok = hf_tokenizer(a.tokenizer)

    # Optional linear projection if dims ever differ (identity when 384 == 384)
    t_dim = teachers[0].enc.config.hidden_size
    proj: nn.Module = nn.Identity() if cfg.d == t_dim else nn.Linear(cfg.d, t_dim, bias=False).to(device)
    params = list(student.parameters()) + (list(proj.parameters()) if cfg.d != t_dim else [])
    groups = [{"params": params, "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01, **fused_adamw_kwargs(groups))
    total_steps = a.epochs * ((len(texts) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, total_steps), pct_start=0.08)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.time()
    log = []
    for ep in range(a.epochs):
        student.train()
        rng.shuffle(texts)
        kd_acc = cos_acc = rel_acc = 0.0
        n_b = 0
        for i in range(0, len(texts), a.bs):
            chunk = texts[i : i + a.bs]
            t_enc = t_tok(chunk, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
            s_enc = s_tok(chunk, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
            t_ids, t_mask = t_enc["input_ids"].to(device), t_enc["attention_mask"].to(device)
            s_ids, s_mask = s_enc["input_ids"].to(device), s_enc["attention_mask"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                t_logits, t_emb = teacher_forward_ensemble(teachers, t_ids, t_mask)
                s_logits, s_emb = student.forward_with_emb(s_ids, s_mask)
                s_emb_p = proj(s_emb)
                l_kd = s1_rlvr.s1_kd_loss(s_logits, t_logits, temp=a.kd_temp)
                l_geo, l_cos, l_rel = embedding_geometry_loss(s_emb_p, t_emb, rel_weight=a.rel_weight)
                loss = l_kd + a.emb_weight * l_geo

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            kd_acc += float(l_kd.detach())
            cos_acc += l_cos
            rel_acc += l_rel
            n_b += 1

        entry = {
            "stage0_epoch": ep + 1,
            "kd_loss": round(kd_acc / max(1, n_b), 4),
            "cos_loss": round(cos_acc / max(1, n_b), 4),
            "rel_mse": round(rel_acc / max(1, n_b), 5),
            "elapsed_s": round(time.time() - t0, 1),
        }
        log.append(entry)
        print(json.dumps(entry), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": student.state_dict(), "config": cfg.to_dict(), "stage0_log": log}, a.out)
    print(json.dumps({"saved": str(a.out), "rows": len(texts), "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
