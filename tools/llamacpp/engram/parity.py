#!/usr/bin/env python3
"""Parity: llama.cpp (with engram-llama.patch) against the PyTorch EngramLlama, greedy, token by token.

    parity.py --backbone DIR/hf-backbone [--engram DIR/engram.pt] --server http://127.0.0.1:PORT

The server must run the GGUF written by convert_engram_gguf.py from the same checkpoint (without --engram: the plain
backbone GGUF, the regression check). Start it with a small batch (`-b 16 -ub 16`) so that long prompts span several
ubatches and the n-gram history across ubatches is exercised. For each prompt, both sides decode greedily; reported:
whether the generated ids are identical, and the largest |p_llama - p_torch| over the top-k candidates of every step.
PyTorch recomputes the full sequence at every step (no cache), so it is the reference for llama.cpp's KV + history.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

SCRATCH = pathlib.Path(__file__).resolve().parents[2] / "training" / "scratch"


def load_reference(backbone: pathlib.Path, engram_pt: pathlib.Path | None):
    import torch
    from transformers import LlamaForCausalLM
    lm = LlamaForCausalLM.from_pretrained(str(backbone), torch_dtype=torch.float32).eval()
    if engram_pt is None:
        return lm, lambda ids: lm(input_ids=ids).logits
    sys.path.insert(0, str(SCRATCH))
    import engram as E
    blob = torch.load(engram_pt, map_location="cpu", weights_only=False)
    model = E.EngramLlama(lm, E.EngramConfig.from_dict(blob["config"])).eval()
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    if unexpected or any(not k.startswith("lm.") for k in missing):
        raise SystemExit(f"engram.pt does not match the model: missing {missing[:5]} unexpected {unexpected[:5]}")
    return model, lambda ids: model(ids).logits


def torch_greedy(forward, prompt: list[int], n: int, k: int) -> tuple[list[int], list[dict[int, float]]]:
    import torch
    ids = list(prompt)
    out, probs = [], []
    with torch.no_grad():
        for _ in range(n):
            p = torch.softmax(forward(torch.tensor([ids]))[0, -1].double(), -1)
            top = torch.topk(p, k)
            probs.append({int(i): float(v) for v, i in zip(top.values, top.indices)})
            nxt = int(top.indices[0])
            out.append(nxt)
            ids.append(nxt)
    return out, probs


def server_greedy(url: str, prompt: list[int], n: int, k: int) -> tuple[list[int], list[dict[int, float]]]:
    body = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "top_k": 1, "n_probs": k, "cache_prompt": False,
            "post_sampling_probs": False, "samplers": ["top_k"], "ignore_eos": True, "return_tokens": True}
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    toks = [int(t) for t in r.get("tokens", [])]
    probs = []
    for step in r.get("completion_probabilities", []):
        cands = step.get("top_logprobs") or step.get("top_probs") or step.get("probs") or []
        d = {}
        for c in cands:
            tid = int(c.get("id", c.get("tok", -1)))
            if "logprob" in c:
                import math
                d[tid] = math.exp(float(c["logprob"]))
            else:
                d[tid] = float(c.get("prob", 0.0))
        probs.append(d)
    if not toks:
        toks = [int(s.get("id", -1)) for s in r.get("completion_probabilities", [])]
    return toks, probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", type=pathlib.Path, required=True)
    ap.add_argument("--engram", type=pathlib.Path, default=None)
    ap.add_argument("--server", required=True)
    ap.add_argument("--n", type=int, default=12, help="tokens to decode per prompt")
    ap.add_argument("--k", type=int, default=8, help="top-k candidates compared per step")
    ap.add_argument("--lengths", default="1,2,3,7,40,97", help="prompt lengths (> -ub crosses ubatches)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import random
    _, forward = load_reference(a.backbone, a.engram)
    vocab = json.loads((a.backbone / "config.json").read_text())["vocab_size"]
    rng = random.Random(a.seed)
    worst = 0.0
    same = True
    rows = []
    for length in (int(x) for x in a.lengths.split(",")):
        prompt = [rng.randrange(1, vocab) for _ in range(length)]
        t_ids, t_probs = torch_greedy(forward, prompt, a.n, a.k)
        s_ids, s_probs = server_greedy(a.server, prompt, a.n, a.k)
        ids_ok = t_ids == s_ids
        diff = 0.0
        for tp, sp in zip(t_probs, s_probs):
            for tid, pv in tp.items():
                if tid in sp:
                    diff = max(diff, abs(sp[tid] - pv))
        rows.append({"prompt_len": length, "ids_identical": ids_ok, "max_prob_diff": round(diff, 6),
                     "steps_compared": min(len(t_probs), len(s_probs))})
        same &= ids_ok
        worst = max(worst, diff)
    print(json.dumps({"engram": a.engram is not None, "all_ids_identical": same, "max_prob_diff": round(worst, 6),
                      "prompts": rows}, indent=1))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
