#!/usr/bin/env python3
"""Keep the GRPO prompts a model gets right only sometimes, using cheap rollouts on llama-server.

    filter_rows.py --rows train.jsonl --server http://127.0.0.1:PORT/v1 --out filtered.jsonl [--skip 830] [--k 4]

GRPO learns nothing from a prompt whose rollouts all hit or all miss. In GRPO v4 that was 80% of the prompts, each
costing a full group of rollouts in the trainer: 830 prompts in 4 hours gave about 41 updates. Here every row gets K
sampled answers from the current policy as a GGUF; rows with 1..K-1 hits are written to --out with their "hits".

The view, prompt and size cap are the trainer's (grpo_ground.py); start the server with --image-min-tokens 1024 to
match its --min-pixels. Every scored row is appended to OUT.scores.jsonl, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import random
import sys
import time
import urllib.request
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bench_industry as BI  # noqa: E402
from grpo_ground import compute_grounding_reward, load_rows_jsonl  # noqa: E402


def informative(hits: int, k: int) -> bool:
    return 0 < hits < k


def request_body(row: dict[str, Any], temp: float, max_tokens: int, seed: int, image_b64: str) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": BI.PROMPT_TMPL.format(instr=row["instruction"])}]}],
        "temperature": temp, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "max_tokens": max_tokens, "seed": seed,
        "cache_prompt": True,             # the K samples of a row share the encoded image and the prompt
    }


def encode_view(row: dict[str, Any], thumb: int) -> str:
    from PIL import Image
    with Image.open(row["image"]) as src:
        im = src.convert("RGB")
    if row.get("view"):
        im = im.crop(tuple(row["view"]))
    im.thumbnail((thumb, thumb))
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=pathlib.Path, required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N rows (already trained on)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--thumb", type=int, default=1600)
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--want", type=int, default=0, help="stop after this many kept rows (0 = score all)")
    ap.add_argument("--budget-min", type=float, default=0)
    ap.add_argument("--sort-difficulty", action="store_true",
                    help="order kept rows with middle-difficulty prompts (hits nearest k/2) first")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    load_rows_jsonl(a.rows)                # refuses EVAL_ONLY trees
    raw = [json.loads(x) for x in a.rows.read_text(encoding="utf-8").splitlines() if x.strip()]
    scores = a.out.with_name(a.out.name + ".scores.jsonl")
    done = {}
    if scores.exists():
        done = {r["n"]: r["hits"] for r in map(json.loads, scores.read_text(encoding="utf-8").splitlines())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    fresh = 0
    with scores.open("a", encoding="utf-8") as fh:
        for n in range(a.skip, len(raw)):
            if a.want and sum(informative(h, a.k) for h in done.values()) >= a.want:
                break
            if a.budget_min and (time.monotonic() - t0) / 60 >= a.budget_min:
                break
            if n in done:
                continue
            img = encode_view(raw[n], a.thumb)
            hits = 0
            for s in range(a.k):
                body = request_body(raw[n], a.temp, a.max_new_tokens, 1000 * n + s, img)
                req = urllib.request.Request(a.server.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    rep = json.load(r)["choices"][0]["message"]["content"] or ""
                hits += int(compute_grounding_reward(rep, tuple(raw[n]["bbox"]))[1])
            done[n] = hits
            fh.write(json.dumps({"n": n, "hits": hits}) + "\n")
            fh.flush()
            fresh += 1
            if fresh % 100 == 0:
                kept = sum(informative(h, a.k) for h in done.values())
                print(f"[filter] scored={len(done)} kept={kept} ({(time.monotonic() - t0) / fresh:.2f} s/row)", flush=True)
    keep = [{**raw[n], "hits": h, "k": a.k} for n, h in sorted(done.items()) if informative(h, a.k)]
    if a.sort_difficulty:
        rng = random.Random(a.seed)
        keep.sort(key=lambda r: (abs(r["hits"] - a.k / 2.0), rng.random()))
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    hist = {h: sum(v == h for v in done.values()) for h in range(a.k + 1)}
    print(json.dumps({"scored": len(done), "kept": len(keep), "hits_histogram": hist,
                      "minutes": round((time.monotonic() - t0) / 60, 1)}))
    return 0 if keep else 1


if __name__ == "__main__":
    sys.exit(main())
