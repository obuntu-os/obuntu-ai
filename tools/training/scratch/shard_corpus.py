#!/usr/bin/env python3
"""Tokenise a pretraining corpus once into fixed-size uint16 shards + manifest.json.

Streaming FineWeb-Edu from the Hub every Kaggle session wastes hours and hits rate limits. Run this once
(any machine), upload the output folder as a Kaggle dataset, and mount it in every chained session.

    # 16k BPE tokenizer in the style of kaggle/s2_scratch_train.py (skip if you already have a tokenizer.json)
    shard_corpus.py train-tokenizer --out tok/tokenizer.json --source web=parquet:raw/fineweb --docs 15000

    shard_corpus.py shard --out shards --tokenizer tok/tokenizer.json --workers 8 \\
        --source web=parquet:raw/fineweb/sample/10BT \\
        --source code=jsonl:raw/code.jsonl --source tools=jsonl:raw/toolace.jsonl \\
        --max_tokens web=3000000000
    shard_corpus.py verify shards          # re-hash every shard against manifest.json

Source kinds (`NAME=KIND:LOCATION`):
  parquet  a .parquet file or a directory of them (column --text_key, default `text`), sorted file order
  jsonl    a .jsonl file or directory of them; one JSON object per line. `text` is used if present, else a
           chat row (`conversations` / `messages`, plus optional `system`; ToolACE / Glaive style) is rendered
           with the <|system|> / <|user|> / <|assistant|> markers of s2_scratch_train.py
  hf       `hf:REPO:CONFIG[:SPLIT]` streamed with `datasets` (e.g. hf:HuggingFaceFW/fineweb-edu:sample-10BT);
           pin --hf_revision for a reproducible corpus

Format. Every document is encoded without special tokens and followed by one EOS id. A source is one long token
stream cut into shards of exactly --shard_tokens tokens (the last shard of a source may be shorter); documents
may straddle a shard boundary. Shards never mix sources, so the mix is chosen at load time (token_loader.py).
Files are `<source>-<index>.u16` (little-endian uint16, memmap-friendly) next to manifest.json.

Deterministic and resumable. Output depends only on the inputs, tokenizer and flags, not on --workers (batches
are encoded in parallel but consumed in order). Each manifest shard entry records where in the source the next
shard starts (`next_row`, `next_offset`), and the manifest is rewritten atomically after every shard, so a
killed run resumes by re-running the same command. A trailing partial shard is regenerated on resume, which is
how raising --max_tokens extends a corpus.

Refuses any local input under a directory that holds an `.EVAL_ONLY` (or `EVAL_ONLY`) marker, the same rule as
tools/datasets/decontam.py. Dependencies: numpy (+ tokenizers, pyarrow, datasets only for the kinds that need them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import sys
from collections import deque
from typing import Iterator

import numpy as np

MANIFEST_VERSION = 1
EVAL_MARKERS = (".EVAL_ONLY", "EVAL_ONLY")
DEFAULT_SHARD_TOKENS = 100_000_000
S2_SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
BYTE_TOKENIZER = "byte"   # built-in stand-in: ids 0-255 are bytes, 256 is EOS (tests and smoke runs)


# ----------------------------------------------------------------------------- EVAL_ONLY guard
def find_eval_marker(path: str | pathlib.Path) -> pathlib.Path | None:
    """The first EVAL_ONLY marker at, above, or (for a directory) anywhere below `path`."""
    p = pathlib.Path(path).resolve()
    for d in [p, *p.parents]:
        for m in EVAL_MARKERS:
            if (d / m).exists():
                return d / m
    if p.is_dir():
        for root, dirs, files in os.walk(p):
            for m in EVAL_MARKERS:
                if m in files or m in dirs:
                    return pathlib.Path(root) / m
    return None


def refuse_eval_only(paths) -> None:
    for p in paths:
        hit = find_eval_marker(p)
        if hit is not None:
            raise SystemExit(f"refusing to train on evaluation data: {p} is under the marker {hit}")


# ----------------------------------------------------------------------------- tokenizers
class ByteEncoder:
    fingerprint = hashlib.sha256(b"builtin:byte-v1").hexdigest()
    vocab_size = 257
    eos_id = 256
    eos_token = "<eos>"
    file = None

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [list(t.encode("utf-8")) for t in texts]


class HFEncoder:
    """A `tokenizers` tokenizer.json (e.g. `hf/tokenizer.json` saved by s2_scratch_train.py)."""

    def __init__(self, path: str, eos_token: str = "<|eos|>"):
        from tokenizers import Tokenizer
        self.file = str(path)
        self.fingerprint = sha256_file(pathlib.Path(path))
        self.tok = Tokenizer.from_file(str(path))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.vocab_size = self.tok.get_vocab_size()
        self.eos_token = eos_token
        eos = self.tok.token_to_id(eos_token)
        if eos is None:
            raise SystemExit(f"EOS token {eos_token!r} is not in {path}; pass --eos_token")
        self.eos_id = eos
        if self.vocab_size > 65536:
            raise SystemExit(f"vocab {self.vocab_size} does not fit uint16")

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]


def load_encoder(tokenizer: str, eos_token: str = "<|eos|>"):
    return ByteEncoder() if tokenizer == BYTE_TOKENIZER else HFEncoder(tokenizer, eos_token)


_ENC = None   # per-process encoder (set by the pool initializer, or lazily in-process)


def _init_worker(tokenizer: str, eos_token: str) -> None:
    global _ENC
    _ENC = load_encoder(tokenizer, eos_token)


def _encode_job(texts: list[str]):
    """Encode a batch of documents: (concatenated uint16 ids, per-document lengths). EOS closes each document."""
    ids = _ENC.encode_batch(texts)
    lens = np.fromiter((len(i) + 1 for i in ids), dtype=np.int64, count=len(ids))
    out = np.empty(int(lens.sum()), dtype=np.uint16)
    pos = 0
    for i, n in zip(ids, lens):
        out[pos:pos + n - 1] = i
        out[pos + n - 1] = _ENC.eos_id
        pos += int(n)
    return out, lens


# ----------------------------------------------------------------------------- sources
def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse_source(spec: str) -> tuple[str, str, str]:
    name, sep, rest = spec.partition("=")
    kind, sep2, loc = rest.partition(":")
    if not (sep and sep2 and name and loc) or not name.replace("-", "").replace("_", "").isalnum():
        raise SystemExit(f"bad --source {spec!r}; expected NAME=KIND:LOCATION (NAME is letters, digits, - or _)")
    if kind not in ("parquet", "jsonl", "hf"):
        raise SystemExit(f"unknown source kind {kind!r} in {spec!r}")
    return name, kind, loc


def _files(loc: str, suffixes: tuple[str, ...]) -> list[pathlib.Path]:
    p = pathlib.Path(loc)
    if p.is_dir():
        fs = sorted(f for f in p.rglob("*") if f.is_file() and f.name.endswith(suffixes))
    elif p.is_file():
        fs = [p]
    else:
        raise SystemExit(f"source path not found: {loc}")
    if not fs:
        raise SystemExit(f"no {'/'.join(suffixes)} files under {loc}")
    return fs


def render_chat(row: dict) -> str | None:
    """ToolACE / Glaive style rows -> the <|role|> text layout used by s2_scratch_train.py."""
    convs = row.get("conversations") or row.get("messages")
    if not convs:
        return None
    parts = []
    if row.get("system"):
        parts.append(f"<|system|>\n{str(row['system']).strip()}")
    for turn in convs:
        role = str(turn.get("from") or turn.get("role") or "user")
        val = str(turn.get("value") if turn.get("value") is not None else turn.get("content") or "").strip()
        parts.append(f"<|{role}|>\n{val}")
    return "\n".join(parts)


def _row_text(row: dict, text_key: str) -> str | None:
    t = row.get(text_key)
    if isinstance(t, str):
        return t
    return render_chat(row)


def iter_rows(kind: str, loc: str, start_row: int, text_key: str, hf_revision: str | None
              ) -> Iterator[tuple[int, str | None]]:
    """(raw row index, text or None) from row `start_row` on; the index counts every row of the source in order."""
    if kind == "parquet":
        import pyarrow.parquet as pq
        row = 0
        for f in _files(loc, (".parquet",)):
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                n = pf.metadata.row_group(rg).num_rows
                if row + n <= start_row:           # skip whole row groups without reading them
                    row += n
                    continue
                for t in pf.read_row_group(rg, columns=[text_key]).column(text_key).to_pylist():
                    if row >= start_row:
                        yield row, t if isinstance(t, str) else None
                    row += 1
    elif kind == "jsonl":
        row = 0
        for f in _files(loc, (".jsonl", ".json")):
            with f.open(encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    if row >= start_row:
                        try:
                            yield row, _row_text(json.loads(ln), text_key)
                        except json.JSONDecodeError:
                            yield row, None
                    row += 1
    else:   # hf
        from datasets import load_dataset
        repo, _, rest = loc.partition(":")
        config, _, split = rest.partition(":")
        ds = load_dataset(repo, config or None, split=split or "train", streaming=True, revision=hf_revision)
        if start_row:
            ds = ds.skip(start_row)
        for i, r in enumerate(ds, start=start_row):
            yield i, _row_text(r, text_key)


def iter_docs(kind, loc, start_row, text_key, min_chars, hf_revision):
    for row, t in iter_rows(kind, loc, start_row, text_key, hf_revision):
        t = (t or "").strip()
        if len(t) >= min_chars:
            yield row, t


def _batches(docs, batch_docs: int):
    rows: list[int] = []
    texts: list[str] = []
    for row, t in docs:
        rows.append(row)
        texts.append(t)
        if len(texts) >= batch_docs:
            yield rows, texts
            rows, texts = [], []
    if texts:
        yield rows, texts


def encoded_docs(docs, args, pool) -> Iterator[tuple[int, np.ndarray]]:
    """(row, uint16 ids incl. EOS) in source order. Bounded look-ahead keeps memory flat and order fixed."""
    def split(rows, out):
        ids, lens = out
        pos = 0
        for r, n in zip(rows, lens):
            yield r, ids[pos:pos + n]
            pos += int(n)

    if pool is None:
        global _ENC
        if _ENC is None:
            _ENC = load_encoder(args.tokenizer, args.eos_token)
        for rows, texts in _batches(docs, args.batch_docs):
            yield from split(rows, _encode_job(texts))
        return
    pending: deque = deque()
    try:
        for rows, texts in _batches(docs, args.batch_docs):
            pending.append((rows, pool.apply_async(_encode_job, (texts,))))
            if len(pending) >= 2 * args.workers:
                r, fut = pending.popleft()
                yield from split(r, fut.get())
        while pending:
            r, fut = pending.popleft()
            yield from split(r, fut.get())
    finally:
        # A token cap stops the reader with jobs still in flight. Pool.terminate() while workers are writing
        # large results into the pipe deadlocked at exit (2026-12-22), so let them finish first.
        for _, fut in pending:
            fut.wait()


# ----------------------------------------------------------------------------- manifest + shards
def atomic_write(path: pathlib.Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_manifest(out: pathlib.Path, man: dict) -> None:
    by_source: dict[str, int] = {}
    for s in man["shards"]:
        by_source[s["source"]] = by_source.get(s["source"], 0) + s["tokens"]
    total = sum(by_source.values())
    man["totals"] = {"tokens": total, "by_source": by_source,
                     "mix": {k: round(v / total, 6) for k, v in by_source.items()} if total else {}}
    atomic_write(out / "manifest.json", (json.dumps(man, indent=1, sort_keys=True) + "\n").encode())


def shard_name(source: str, index: int) -> str:
    return f"{source}-{index:05d}.u16"


def write_shard(out: pathlib.Path, source: str, index: int, arr: np.ndarray) -> str:
    data = arr.astype("<u2", copy=False).tobytes()
    atomic_write(out / shard_name(source, index), data)
    return hashlib.sha256(data).hexdigest()


def build_source(out, man, name, kind, loc, args, pool) -> None:
    S = args.shard_tokens
    limit = args.limits.get(name)
    src = man["sources"].setdefault(name, {"kind": kind, "origin": _origin(kind, loc)})
    src["limit"] = limit
    mine = [s for s in man["shards"] if s["source"] == name]
    have = sum(s["tokens"] for s in mine)
    if limit is not None and have >= limit:
        print(f"{name}: limit {limit} already met ({have} tokens)", flush=True)
        return
    if mine and mine[-1]["partial"]:                    # a short trailing shard is regenerated, never appended to
        have -= mine[-1]["tokens"]
        man["shards"].remove(mine.pop())
    start_row = mine[-1]["next_row"] if mine else 0
    skip_tokens = mine[-1]["next_offset"] if mine else 0
    index = len(mine)
    pieces: list[list] = []      # [row, ids, tokens of that document already written to earlier shards]
    count = 0

    def emit(want: int) -> None:
        """Write the next shard from the first `want` buffered tokens; keep the rest."""
        nonlocal pieces, count, index, have
        flat = np.concatenate([p[1] for p in pieces])
        shard = flat[:want]
        cum, next_row, next_off, rest = 0, None, 0, []
        for row, ids, base in pieces:     # find where the next shard starts: (document, tokens already used)
            n = len(ids)
            if next_row is None:
                if cum + n > want:
                    cut = want - cum
                    next_row, next_off = row, base + cut
                    rest.append([row, ids[cut:], base + cut])
                elif cum + n == want:
                    next_row, next_off = row + 1, 0
            else:
                rest.append([row, ids, base])
            cum += n
        sha = write_shard(out, name, index, shard)
        man["shards"].append({"file": shard_name(name, index), "source": name, "index": index,
                              "tokens": int(len(shard)), "sha256": sha, "partial": len(shard) < S,
                              "next_row": int(next_row), "next_offset": int(next_off)})
        have += len(shard)
        index += 1
        pieces, count = rest, count - len(shard)
        src.update(tokens=have, next_row=int(next_row), next_offset=int(next_off))
        save_manifest(out, man)
        print(f"{name}: shard {index - 1} ({len(shard)} tokens, {have} total)", flush=True)

    hit_limit = False
    docs = iter_docs(kind, loc, start_row, args.text_key, args.min_chars, args.hf_revision)
    for row, ids in encoded_docs(docs, args, pool):
        if row == start_row and skip_tokens:
            base, ids, skip_tokens = skip_tokens, ids[skip_tokens:], 0
        else:
            base = 0
        if not len(ids):
            continue
        pieces.append([row, ids, base])
        count += len(ids)
        while True:
            want = S if limit is None else min(S, limit - have)
            if want <= 0 or count < want:
                break
            emit(want)
        if limit is not None and have >= limit:
            hit_limit = True
            break
    if not hit_limit and count:
        emit(count)                                      # the source ended: short final shard
    src["exhausted"] = not hit_limit
    save_manifest(out, man)
    print(f"{name}: {have} tokens in {index} shards" + ("" if hit_limit else " (source exhausted)"), flush=True)


def _origin(kind: str, loc: str) -> str:
    return loc if kind == "hf" else f"{pathlib.Path(loc).name}"   # no absolute local paths in the manifest


def _parse_limits(items) -> dict[str, int]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v.isdigit():
            raise SystemExit(f"bad --max_tokens {it!r}; expected NAME=TOKENS")
        out[k] = int(v)
    return out


def cmd_shard(a) -> int:
    srcs = [parse_source(s) for s in a.source]
    names = [n for n, _, _ in srcs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate source names")
    refuse_eval_only(loc for _, kind, loc in srcs if kind != "hf")
    if a.tokenizer != BYTE_TOKENIZER:
        refuse_eval_only([a.tokenizer])
    a.limits = _parse_limits(a.max_tokens)
    unknown = set(a.limits) - set(names)
    if unknown:
        raise SystemExit(f"--max_tokens names not in --source: {sorted(unknown)}")
    enc = load_encoder(a.tokenizer, a.eos_token)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok_info = {"file": None, "sha256": enc.fingerprint, "vocab_size": enc.vocab_size,
                "eos_id": enc.eos_id, "eos_token": enc.eos_token}
    if enc.file:
        tok_info["file"] = "tokenizer.json"
        dst = out / "tokenizer.json"
        if not dst.exists() or sha256_file(dst) != enc.fingerprint:
            atomic_write(dst, pathlib.Path(enc.file).read_bytes())
    fresh = {"version": MANIFEST_VERSION, "dtype": "uint16", "format": "eos-separated",
             "shard_tokens": a.shard_tokens, "min_chars": a.min_chars, "text_key": a.text_key,
             "hf_revision": a.hf_revision, "tokenizer": tok_info, "sources": {}, "shards": []}
    mpath = out / "manifest.json"
    if mpath.exists():
        man = json.loads(mpath.read_text())
        for k in ("version", "shard_tokens", "min_chars", "text_key", "hf_revision"):
            if man.get(k) != fresh[k]:
                raise SystemExit(f"{mpath}: {k} is {man.get(k)!r}, this run uses {fresh[k]!r}; use a new --out")
        if man["tokenizer"]["sha256"] != tok_info["sha256"]:
            raise SystemExit(f"{mpath} was built with a different tokenizer; use a new --out")
        for s in man["shards"]:       # resume only from shards that are really on disk with the right size
            p = out / s["file"]
            if not p.exists() or p.stat().st_size != 2 * s["tokens"]:
                raise SystemExit(f"{p} missing or truncated; delete it and the later shards of {s['source']} "
                                 f"from manifest.json, or use a new --out")
        print(f"resuming: {len(man['shards'])} shards, {sum(s['tokens'] for s in man['shards'])} tokens", flush=True)
    else:
        man = fresh
    if a.workers > 1:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        pool = ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.tokenizer, a.eos_token))
    else:
        pool = None
    try:
        for name, kind, loc in srcs:
            src = man["sources"].get(name)
            if src and src.get("exhausted"):
                print(f"{name}: already exhausted", flush=True)
                continue
            build_source(out, man, name, kind, loc, a, pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    save_manifest(out, man)
    print(json.dumps(man["totals"], indent=1), flush=True)
    return 0


def cmd_verify(a) -> int:
    out = pathlib.Path(a.dir)
    man = json.loads((out / "manifest.json").read_text())
    bad = 0
    for s in man["shards"]:
        p = out / s["file"]
        ok = p.exists() and p.stat().st_size == 2 * s["tokens"] and sha256_file(p) == s["sha256"]
        bad += not ok
        print(("ok   " if ok else "BAD  ") + s["file"], flush=True)
    return 1 if bad else 0


def cmd_train_tokenizer(a) -> int:
    """16,384-token ByteLevel BPE with the special tokens of s2_scratch_train.py (<|eos|> is id 2)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    srcs = [parse_source(s) for s in a.source]
    refuse_eval_only(loc for _, kind, loc in srcs if kind != "hf")
    per = max(1, a.docs // len(srcs))

    def texts():
        for _, kind, loc in srcs:
            for n, (_, t) in enumerate(iter_docs(kind, loc, 0, a.text_key, a.min_chars, a.hf_revision)):
                if n >= per:
                    break
                yield t[:a.max_chars]

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts(), trainer=trainers.BpeTrainer(
        vocab_size=a.vocab, min_frequency=2, special_tokens=S2_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"{out}: vocab {tok.get_vocab_size()}, sha256 {sha256_file(out)}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--source", action="append", required=True, metavar="NAME=KIND:LOCATION")
        p.add_argument("--text_key", default="text")
        p.add_argument("--min_chars", type=int, default=64, help="drop documents shorter than this (recorded)")
        p.add_argument("--hf_revision", default=None)

    p = sub.add_parser("shard", help="tokenise sources into shards (resumable)")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", required=True, help=f"tokenizer.json, or `{BYTE_TOKENIZER}` for the built-in test tokenizer")
    p.add_argument("--eos_token", default="<|eos|>")
    p.add_argument("--shard_tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--batch_docs", type=int, default=512, help="documents per encode_batch call")
    p.add_argument("--max_tokens", action="append", metavar="NAME=TOKENS", help="cap a source (repeatable)")
    p.set_defaults(fn=cmd_shard)

    p = sub.add_parser("verify", help="check every shard against the manifest")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("train-tokenizer", help="train the 16k ByteLevel BPE used by the S2 scratch planner")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--docs", type=int, default=15_000, help="documents used, split evenly across sources")
    p.add_argument("--max_chars", type=int, default=4000)
    p.add_argument("--vocab", type=int, default=16384)
    p.set_defaults(fn=cmd_train_tokenizer)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
