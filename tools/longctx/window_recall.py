#!/usr/bin/env python3
"""What does a fixed, tiny KV cache remember? Recall by question type, on one model.

Arms:
  full       every planted fact in a normal --full-tokens context (what the model itself can do)
  window     --tokens streamed through a cache of --cache tokens (first 4 + most recent, StreamingLLM style)
  bm25       the text stays in RAM; chunks found by BM25 are read into a cache of --cache tokens
  hybrid     same, BM25 + embedding search
  hybrid-big same as hybrid, with --big-cache tokens
  twice      bm25, then a second search with the model's own first answer, then answer again
  twice-big  the same with hybrid search and --big-cache tokens

  window_recall.py --corpus FILE.parquet --arms full,bm25,hybrid --out out.json
"""
import argparse
import json
import random
import re
import time

import torch

import facts
from bm25 import BM25, fuse

SYSTEM = "Answer from the text. If a value changed, use the latest. Reply with the answer only."
SINK, NEW = 4, 40  # Qwen spends one token per digit; 16 cut correct answers short


def sentences(path, tok, want):
    """Sentences of public text, at least `want` tokens in all."""
    import pyarrow.parquet as pq
    out, n = [], 0
    for batch in pq.ParquetFile(path).iter_batches(256, columns=["text"]):
        texts = batch.column("text").to_pylist()
        for t, x in zip(texts, tok(texts)["input_ids"]):
            out += [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
            n += len(x)
            if n >= want:
                return out
    raise SystemExit(f"corpus has only {n} tokens")


def head_tail(tok):
    """Chat template around the text: (before, after(question))."""
    mark = "@@TEXT@@"
    s = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": mark}],
                                tokenize=False, add_generation_prompt=True)
    a, b = s.split(mark)
    return a, lambda q: f"\n\nQuestion: {q}{b}"


def shift(cache, drop, rot):
    """Forget `drop` tokens after the first SINK, moving later keys back by `drop` positions."""
    if drop <= 0:
        return
    cos, sin = rot(drop)
    for l in cache.layers:
        k = l.keys[:, :, SINK + drop:]
        a, b = k.float().chunk(2, -1)
        k = torch.cat([a * cos + b * sin, b * cos - a * sin], -1).to(l.keys.dtype)
        l.keys = torch.cat([l.keys[:, :, :SINK], k], 2)
        l.values = torch.cat([l.values[:, :, :SINK], l.values[:, :, SINK + drop:]], 2)


def rotation(model):
    inv = model.model.rotary_emb.inv_freq
    return lambda d: ((d * inv.float()).cos(), (d * inv.float()).sin())


def size(cache):
    return cache.get_seq_length()


def nbytes(cache):
    return sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)


def copy_cache(cache):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, l in enumerate(cache.layers):
        c.update(l.keys.clone(), l.values.clone(), i)
    return c


@torch.inference_mode()
def reply(model, tok, ids, cache=None):
    """Greedy answer after feeding `ids` on top of `cache` (which is modified)."""
    from transformers import DynamicCache
    cache, out = cache if cache is not None else DynamicCache(), []
    x = torch.tensor([ids], device=model.device)
    for _ in range(NEW):
        t = model(input_ids=x, past_key_values=cache, logits_to_keep=1).logits[0, -1].argmax().item()
        if t == tok.eos_token_id or tok.decode([t]).startswith("<|"):
            break
        out.append(t)
        x = torch.tensor([[t]], device=model.device)
    return tok.decode(out).strip()


class Dense:
    """Sentence embeddings, mean pooled."""

    def __init__(self, name, chunks, device):
        from transformers import AutoModel, AutoTokenizer
        self.tok, self.m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()
        self.e = torch.cat([self.embed(chunks[i:i + 256]) for i in range(0, len(chunks), 256)])

    @torch.inference_mode()
    def embed(self, texts):
        b = self.tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.m.device)
        h, m = self.m(**b).last_hidden_state, b["attention_mask"][..., None]
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)

    def top(self, q, k):
        return (self.e @ self.embed([q])[0]).topk(min(k, len(self.e))).indices.tolist()


def run_full(model, tok, sents, items, a):
    """Groups of 10 questions per kind; each group's facts sit in one ordinary context."""
    from transformers import DynamicCache
    before, after = head_tail(tok)
    per = 10 * len(facts.KINDS)
    for g in range(0, len(items), per):
        group, rng = items[g:g + per], random.Random(g)
        need, start = a.full_tokens - sum(len(tok(f)["input_ids"]) for it in group for f in it["facts"]), g * 50
        fill = tok(" ".join(sents[start:start + a.full_tokens // 5]))["input_ids"][:need]
        body = re.split(r"(?<=[.!?])\s+", tok.decode(fill))
        ids = tok(before + " ".join(facts.plant(body, group, rng)))["input_ids"]
        cache = DynamicCache()
        with torch.inference_mode():
            for i in range(0, len(ids), 512):
                model(input_ids=torch.tensor([ids[i:i + 512]], device=model.device), past_key_values=cache, logits_to_keep=1)
        for it in group:
            yield it, reply(model, tok, tok(after(it["question"]))["input_ids"], cache), size(cache)
            cache.crop(len(ids) - size(cache))  # negative: drop that many


def run_lookup(model, tok, chunks, items, search, budget, twice=False):
    before, after = head_tail(tok)

    def answer(it, ranking):
        head, tail = tok(before)["input_ids"], tok(after(it["question"]))["input_ids"]
        room, picked = budget - len(head) - len(tail) - NEW, []
        for i in ranking:
            n = len(tok(chunks[i] + "\n")["input_ids"])
            if n > room:
                break
            picked.append(i)
            room -= n
        text = "\n".join(chunks[i] for i in sorted(picked))
        ids = tok(before + text + after(it["question"]))["input_ids"]
        assert len(ids) + NEW <= budget, (len(ids), budget)
        need = it["facts"][-1:] if it["kind"] == "update" else it["facts"]
        return reply(model, tok, ids), len(ids) + NEW, all(any(f in chunks[i] for i in picked) for f in need)

    for it in items:
        first = search(it["question"])
        out = answer(it, first)
        if twice:
            out = answer(it, fuse(first, search(out[0])))
        yield (it, *out)


def run_window(model, tok, ids, items, a, info):
    from transformers import DynamicCache
    _, after = head_tail(tok)
    before, _ = head_tail(tok)
    rot, cache, step = rotation(model), DynamicCache(), a.cache // 4
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    peak, nll, t0 = 0, [], time.time()
    with torch.inference_mode():
        for i in range(0, len(ids), step):
            part = torch.tensor([ids[i:i + step]], device=model.device)
            shift(cache, size(cache) + part.shape[1] - a.cache, rot)
            model(input_ids=part, past_key_values=cache, logits_to_keep=1)
            peak = max(peak, nbytes(cache))
            if i and i // step % 4096 == 0:
                print(f"  streamed {i} tokens, {i / (time.time() - t0):.0f}/s", flush=True)
    info.update(streamed=len(ids), stream_seconds=round(time.time() - t0, 1), cache_peak_bytes=peak)
    if model.device.type == "cuda":
        info["vram_peak_bytes"] = torch.cuda.max_memory_allocated()

    def ask(extra, q):
        c, t = copy_cache(cache), tok(extra + "\n\n" + SYSTEM + after(q))["input_ids"]
        shift(c, size(c) + len(t) + NEW - a.cache, rot)
        r = reply(model, tok, t, c)
        assert size(c) <= a.cache
        return r

    for it in items:
        yield it, ask("", it["question"]), a.cache, None
    # Control: the same facts, said just before the question, so a miss above means "forgotten", not "broken".
    for it in items:
        if it["kind"] == "unique":
            yield dict(it, kind="unique-just-said"), ask(" " + it["facts"][0], it["question"]), a.cache, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--embed", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--arms", default="full,bm25,hybrid,twice,hybrid-big,twice-big,window")
    p.add_argument("--tokens", type=int, default=4 * 1024 * 1024)
    p.add_argument("--full-tokens", type=int, default=16384)
    p.add_argument("--cache", type=int, default=256)
    p.add_argument("--big-cache", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=48, help="tokens per stored chunk; neighbours overlap by half")
    p.add_argument("--n", type=int, default=50, help="questions per kind")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32 if a.device == "cpu" else torch.float16, attn_implementation="sdpa").to(a.device).eval()
    items, arms = facts.make(a.n, a.seed), a.arms.split(",")
    sents = sentences(a.corpus, tok, a.tokens)
    res = {"args": vars(a), "arms": {}}

    ids = chunks = None
    if set(arms) - {"full"}:
        ids = tok(" ".join(facts.plant(sents, items, random.Random(a.seed + 1))))["input_ids"]
        res["stream_tokens"] = len(ids)
    if set(arms) - {"full", "window"}:
        t0 = time.time()
        half = a.chunk // 2
        chunks = tok.batch_decode([ids[i:i + a.chunk] for i in range(0, len(ids), half)])
        sparse = BM25(chunks)
        res["index"] = {"chunks": len(chunks), "bm25_seconds": round(time.time() - t0, 1), "text_bytes": sum(map(len, chunks)) // 2}
        if set(arms) - {"full", "window", "bm25", "twice"}:
            t0 = time.time()
            dense = Dense(a.embed, chunks, a.device)
            res["index"].update(embed_seconds=round(time.time() - t0, 1), embed_bytes=dense.e.nbytes)
    for arm in arms:
        info, rows, t0 = {}, [], time.time()
        if arm == "full":
            gen = run_full(model, tok, sents, items, a)
        elif arm == "window":
            gen = run_window(model, tok, ids, items, a, info)
        else:
            both = lambda q: fuse(sparse.top(q, 100), dense.top(q, 100))
            search = (lambda q: sparse.top(q, 100)) if arm in ("bm25", "twice") else both
            gen = run_lookup(model, tok, chunks, items, search, a.big_cache if arm.endswith("big") else a.cache, arm.startswith("twice"))
        for it, r, used, *found in gen:
            rows.append(dict(kind=it["kind"], q=it["question"], want=it["answer"], got=r, ok=facts.correct(it, r),
                             used=used, found=found[0] if found else None,
                             cut=len(tok(r)["input_ids"]) >= NEW))
        by = {}
        for r in rows:
            by.setdefault(r["kind"], []).append(r)
        info["recall"] = {k: [sum(r["ok"] for r in v), len(v)] for k, v in by.items()}
        info["all_facts_found"] = {k: [sum(bool(r["found"]) for r in v), len(v)] for k, v in by.items()}
        info["replies_cut_short"] = sum(r["cut"] for r in rows)
        info["max_cache_tokens"], info["seconds"] = max(r["used"] for r in rows), round(time.time() - t0, 1)
        res["arms"][arm] = dict(info, rows=rows)
        print(arm, json.dumps(info), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
