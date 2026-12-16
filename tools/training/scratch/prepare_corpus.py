#!/usr/bin/env python3
"""Corpus + tokenizer for obuntu-enc, Obuntu's from-scratch tiny encoder (CPU only).

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python -I tools/training/scratch/prepare_corpus.py \
        --raw /root/obuntu-models/scratch/raw --out /root/obuntu-models/scratch [--stage all]

Stages (--stage domain | tokenizer | tokenize | all):
  domain     (decontaminated against the S1/S2 held-out sets, see EVAL_SOURCES and decontam.py)
             Obuntu-domain text built locally from the repo and the generated datasets, TRAIN splits only
             (no test/dev phrasings leak into pretraining): gen_actions utterances + action labels/menu
             paths/app names, gen_router rows, gen_plans goals + step instructions, docs/*.md, README.md,
             overlay Python docstrings and argparse help strings, overlay .desktop Name/Comment.
             No personal data: nothing is read from any home directory.
  tokenizer  WordPiece, 16k vocab, BertNormalizer(lowercase) + BertPreTokenizer + [CLS] A [SEP] template,
             i.e. the same component types as the shipped MiniLM tokenizer.json, so the Rust `tokenizers`
             crate (features convert, wordpiece, normalizers) loads it unchanged. Trained on a web sample
             plus the domain text.
  tokenize   web.u16 / domain.u16 token streams (documents / lines separated by [SEP]) + manifest.json.
  manifest   (re)write manifest.json from the streams on disk, after trimming each to its last [SEP]
             (also used when a tokenise run was stopped early).

Web text: HuggingFaceFW/fineweb-edu, sample/10BT shards (ODC-By 1.0, also subject to Common Crawl's
terms of use), pinned revision, downloaded once into --raw (first --web_docs documents used).
British English (--uk, streams govuk.u16 + hansard.u16, ~20 % of pretraining batches together):
  - GOV.UK pages from fetch_govuk.py (Open Government Licence v3.0);
  - UK Hansard, common-pile/uk_hansard_filtered shard 0000 (Open Parliament Licence v3.0), English
    documents from 1990 on, cut into ~4,000-character chunks, up to --hansard_chars characters.
The tokenizer is trained on web + GOV.UK + Hansard + domain text, so British spellings (colour,
organise, favourites, programme, tyre) and the pound sign are in the vocabulary.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import random
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import obuntu_paths as _paths  # noqa: E402
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]   # ids 0..4
VOCAB = 16384
MAX_LEN = 64
EVAL_SOURCES = [pathlib.Path("/root/obuntu-models/s1-heldout"),            # S1 test + dev + everyday (EVAL_ONLY)
                pathlib.Path("/root/obuntu-models/s2-data/plans_test.jsonl"),
                pathlib.Path("/root/obuntu-models/s2-data/plans_dev.jsonl")]
BRITISH = {
    "govuk": {"source": "GOV.UK Search + Content API (fetch_govuk.py), formats guide/answer/detailed_guide/transaction/"
                        "simple_smart_answer/news_story", "license": "Open Government Licence v3.0",
              "attribution": "Contains public sector information licensed under the Open Government Licence v3.0."},
    "hansard": {"dataset": "common-pile/uk_hansard_filtered", "revision": "c88adc44309aa255a41b51cef93ba783f775fe23",
                "files": ["uk_hansard-0000.json.gz"], "filter": "metadata.language == en, year >= 1990",
                "license": "Open Parliament Licence v3.0",
                "attribution": "Contains Parliamentary information licensed under the Open Parliament Licence v3.0."},
}


def read_jsonl(p: pathlib.Path):
    with p.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def md_lines(p: pathlib.Path):
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = re.sub(r"[`*_#>|]+", " ", ln)
        ln = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", ln)   # links: keep the text only
        ln = re.sub(r"https?://\S+", " ", ln)
        ln = re.sub(r"\s+", " ", ln).strip(" -:")
        if len(ln) > 12 and not re.fullmatch(r"[-=: ]+", ln):
            yield ln


def py_strings(p: pathlib.Path):
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return
    doc = ast.get_docstring(tree)
    if doc:
        yield from (s for s in (x.strip() for x in doc.split("\n\n")) if len(s) > 12)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            yield ast.get_docstring(node).split("\n\n")[0]
        if isinstance(node, ast.keyword) and node.arg in ("help", "description") \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            yield node.value.value


def domain_text(data: pathlib.Path, s2: pathlib.Path) -> tuple[list[str], dict[str, int]]:
    out: dict[str, list[str]] = {k: [] for k in ("utterances", "router", "actions", "plans", "docs", "overlay")}
    for u in read_jsonl(data / "actions/utterances.jsonl"):
        if u["split"] == "train":
            out["utterances"].append(u["text"])
    for r in read_jsonl(data / "router/router.jsonl"):
        if r["split"] == "train" and r["route"] != "act":
            out["router"].append(r["text"])
    for a in read_jsonl(data / "actions/actions.jsonl"):
        out["actions"].append(" ".join([*a.get("path", []), a["label"]]))
        if a.get("phrase") and a["phrase"] != a["label"]:
            out["actions"].append(a["phrase"])
        for spec in (a.get("slots") or {}).values():
            out["actions"].extend(str(x) for x in spec.get("examples") or [])
    plans = s2 / "plans_train.jsonl"
    if plans.exists():
        for row in read_jsonl(plans):
            for m in row["messages"]:
                if m["role"] == "user":
                    out["plans"].append(m["content"].removeprefix("Goal: "))
                elif m["role"] == "assistant":
                    try:
                        for st in json.loads(m["content"]).get("steps", []):
                            out["plans"].append(st.get("instruction", ""))
                    except (json.JSONDecodeError, AttributeError):
                        pass
    for p in sorted([REPO / "README.md", *(REPO / "docs").rglob("*.md")]):
        if p.name != "obuntu-enc.md":
            out["docs"].extend(md_lines(p))
    overlay = _paths.overlay_dir()
    for p in sorted(overlay.rglob("*.py")):
        out["overlay"].extend(" ".join(s.split()) for s in py_strings(p))
    for p in sorted(overlay.rglob("*.desktop")):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.match(r"(Name|GenericName|Comment|Keywords)=", ln):
                out["overlay"].append(ln.split("=", 1)[1].replace(";", " ").strip())
    counts = {}
    lines: list[str] = []
    for k, v in out.items():
        v = list(dict.fromkeys(s.strip() for s in v if s and s.strip()))
        counts[k] = len(v)
        lines.extend(v)
    # never pretrain on evaluation text: drop every line that matches a held-out row (decontam.py rules)
    sys.path.insert(0, str(REPO / "tools/datasets"))
    import decontam
    evals = [p for p in EVAL_SOURCES if p.exists()]
    if not (EVAL_SOURCES[0] / decontam.MARKER).exists():
        raise SystemExit(f"{EVAL_SOURCES[0]} missing or not marked EVAL_ONLY: run decontam_sets.py first")
    d = decontam.Decontaminator(evals)
    kept = [ln for ln in lines if d.keep({"text": ln})]
    counts["dropped_eval_overlap"] = len(lines) - len(kept)
    counts["eval_sources"] = [str(p) for p in evals]
    return kept, counts


def govuk_docs(uk: pathlib.Path):
    p = uk / "govuk.jsonl"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for ln in f:
                try:                      # the fetch may still be appending: skip a partial last line
                    yield json.loads(ln)["text"]
                except (json.JSONDecodeError, KeyError):
                    continue


def hansard_docs(uk: pathlib.Path, max_chars: int, min_year: int = 1990):
    import gzip
    n = 0
    for f in sorted(uk.glob("uk_hansard-*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for ln in fh:
                d = json.loads(ln)
                md = d.get("metadata") or {}
                if md.get("language") != "en" or int(str(md.get("year") or 0)[:4] or 0) < min_year:
                    continue
                text = re.sub(r"https?://\S+", " ", d["text"])
                chunk: list[str] = []
                size = 0
                for para in text.split("\n"):
                    chunk.append(para)
                    size += len(para)
                    if size > 4000:
                        yield "\n".join(chunk)
                        n += size
                        chunk, size = [], 0
                        if n >= max_chars:
                            return
                if chunk:
                    yield "\n".join(chunk)
                    n += size
                if n >= max_chars:
                    return


def web_docs(raw: pathlib.Path, max_docs: int | None = None):
    n = 0
    for f in sorted(raw.glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                yield t
                n += 1
                if max_docs and n >= max_docs:
                    return


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", continuing_subword_prefix="##", max_input_chars_per_word=100))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    return tok


def finish_tokenizer(tok: Tokenizer) -> Tokenizer:
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    tok.enable_truncation(MAX_LEN)
    return tok


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/raw"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch"))
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data"))
    ap.add_argument("--s2", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s2-data"))
    ap.add_argument("--stage", default="all", choices=["domain", "tokenizer", "tokenize", "manifest", "all"])
    ap.add_argument("--uk", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/raw_uk"))
    ap.add_argument("--tok_docs", type=int, default=250_000, help="web docs used to train the tokenizer")
    ap.add_argument("--web_docs", type=int, default=1_000_000, help="web docs tokenised for pretraining")
    ap.add_argument("--streams", default="domain,hansard,web,govuk",
                    help="token streams to (re)write in the tokenize stage, in this order")
    ap.add_argument("--hansard_chars", type=int, default=1_100_000_000)
    a = ap.parse_args(argv)
    corpus = a.out / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    dom_txt = corpus / "domain.txt"
    tok_path = a.out / "tokenizer.json"

    if a.stage in ("domain", "all"):
        lines, counts = domain_text(a.data, a.s2)
        random.Random(7).shuffle(lines)
        dom_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (corpus / "domain_counts.json").write_text(json.dumps(counts, indent=1))
        print("domain lines", counts, flush=True)

    if a.stage in ("tokenizer", "all"):
        dom = dom_txt.read_text(encoding="utf-8").splitlines()

        def it():
            for t in web_docs(a.raw, a.tok_docs):
                yield t
            yield from govuk_docs(a.uk)                     # British spellings, the pound sign
            yield from hansard_docs(a.uk, 250_000_000)
            for _ in range(3):              # domain words get a fair share of the vocab
                for i in range(0, len(dom), 1000):
                    yield "\n".join(dom[i:i + 1000])

        tok = build_tokenizer()
        tr = trainers.WordPieceTrainer(vocab_size=VOCAB, min_frequency=5, special_tokens=SPECIALS,
                                       continuing_subword_prefix="##", show_progress=False)
        tok.train_from_iterator(it(), trainer=tr)
        finish_tokenizer(tok).save(str(tok_path))
        print("tokenizer", tok.get_vocab_size(), flush=True)

    if a.stage in ("tokenize", "all"):
        tok = Tokenizer.from_file(str(tok_path))
        tok.no_truncation()
        sep = tok.token_to_id("[SEP]")
        stats = {}

        def write_stream(name, texts, batch=2000):
            path = corpus / f"{name}.u16"
            n_tok = n_doc = 0
            with path.open("wb") as f:
                buf: list[str] = []

                def flush():
                    nonlocal n_tok, n_doc
                    for e in tok.encode_batch(buf, add_special_tokens=False):
                        arr = np.array(e.ids + [sep], dtype=np.uint16)
                        f.write(arr.tobytes())
                        n_tok += len(arr)
                        n_doc += 1
                    buf.clear()
                for t in texts:
                    buf.append(t)
                    if len(buf) >= batch:
                        flush()
                        if n_doc % 100_000 < batch:
                            print(name, n_doc, n_tok, flush=True)
                flush()
            stats[name] = {"docs": n_doc, "tokens": n_tok, "bytes": path.stat().st_size}

        sources = {"domain": lambda: dom_txt.read_text(encoding="utf-8").splitlines(),
                   "hansard": lambda: hansard_docs(a.uk, a.hansard_chars),
                   "govuk": lambda: govuk_docs(a.uk),
                   "web": lambda: web_docs(a.raw, a.web_docs)}
        for name in a.streams.split(","):
            write_stream(name, sources[name](), batch=500 if name != "domain" else 2000)
        if a.streams.split(",")[-1] != "govuk" or not (a.uk / "govuk.jsonl").exists():
            return 0
        write_manifest(a, tok_path, corpus)
        return 0
    if a.stage == "manifest":
        write_manifest(a, tok_path, corpus)
    return 0


def write_manifest(a, tok_path: pathlib.Path, corpus: pathlib.Path) -> None:
    sep = SPECIALS.index("[SEP]")
    stats = {}
    for name in ("domain", "hansard", "govuk", "web"):
        p = corpus / f"{name}.u16"
        if p.stat().st_size % 2:
            with p.open("r+b") as f:
                f.truncate(p.stat().st_size - 1)
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        tail = arr[-200_000:]
        last = len(arr) - len(tail) + int(np.flatnonzero(tail == sep)[-1]) + 1
        del arr
        with p.open("r+b") as f:
            f.truncate(last * 2)
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        docs = int(sum(int((arr[i:i + 50_000_000] == sep).sum()) for i in range(0, len(arr), 50_000_000)))
        stats[name] = {"docs": docs, "tokens": int(len(arr)), "bytes": p.stat().st_size}
    tok = Tokenizer.from_file(str(tok_path))
    manifest = {
        "web": {"dataset": "HuggingFaceFW/fineweb-edu", "revision": FINEWEB_REV, "config": "sample/10BT",
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(a.raw.glob("*.parquet"))},
                "used": "first tokens.web.docs documents in file order (000, then 001)",
                "license": "ODC-By 1.0 (https://opendatacommons.org/licenses/by/1-0/); also subject to Common Crawl terms of use"},
        "domain": {"sources": json.loads((corpus / "domain_counts.json").read_text()),
                   "note": "generated locally from the Obuntu repo + train splits only; no personal data",
                   "sha256": sha256(corpus / "domain.txt")},
        "british": {**BRITISH, "raw_files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                              for p in sorted(a.uk.glob("uk_hansard-*.json.gz"))}},
        "tokens": stats, "tokenizer": {"vocab": tok.get_vocab_size(), "sha256": sha256(tok_path)},
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    sys.exit(main())
