#!/usr/bin/env python3
"""Rephrase a slice of the REAL goals in the S2 mix into casual British English with a LOCAL model.

    export CUDA_VISIBLE_DEVICES=0
    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/s2_british.py \
        --mix /root/obuntu-models/s2-mix --base /root/obuntu-models/base/Qwen3.5-2B --n 1200

Only the goal (what the person says) changes; the plan stays the rule-derived one, so a rewrite
that drops or changes facts would teach the wrong plan. Every rewrite is therefore checked: all
numbers, quoted strings and app/site names from the plan must survive, the length must stay within
0.5-1.8x, and it must not be a refusal or a list. Failures keep the original goal. No cloud calls.

Writes train.jsonl in place (backup train.orig.jsonl) and british.json (counts + examples).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shutil
import sys

PROMPT = ("Rewrite this request the way a person in the UK would casually say it to a helper: British spelling and "
          "words (mobile, flat, holiday, basket, postcode, mum, trainers, colour), relaxed and a bit loose, maybe "
          "shorter. Keep every name, number, date, quoted text, app and website exactly. Reply with the rewritten "
          "request only.\n\nRequest: ")


def keep_ok(orig: str, new: str, steps: list[dict]) -> bool:
    if not new or len(new) < 0.5 * len(orig) or len(new) > 1.8 * len(orig) + 20:
        return False
    if "\n" in new.strip() or re.search(r"\b(I can't|I cannot|as an ai|sorry)\b", new, re.I):
        return False
    low = new.lower()
    for num in re.findall(r"\d+(?:[.,:]\d+)?", orig):
        if num not in new:
            return False
    for q in re.findall(r"[\"'“‘]([^\"'”’]{2,60})[\"'”’]", orig):
        if q.lower() not in low:
            return False
    for s in steps:
        app = s.get("app", "")
        if app and app.lower() not in ("browser",) and app.lower() in orig.lower() and app.lower() not in low:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", type=pathlib.Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--py-include", default="/root/obuntu-models/pyhdr/root/usr/include")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from train_s2 import pick_device, set_py_include
    from eval_s2 import user_msg
    set_py_include(a.py_include)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    dev = pick_device("cuda")
    src = a.mix / "train.jsonl"
    rows = [json.loads(ln) for ln in src.open()]
    cand = [i for i, r in enumerate(rows) if r.get("source") in ("androidcontrol", "gui-odyssey", "mind2web", "agentnet")]
    random.Random(a.seed).shuffle(cand)
    cand = cand[: a.n]
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0}).eval()
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    ok = bad = 0
    examples = []
    for i in range(0, len(cand), a.bs):
        idx = cand[i:i + a.bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT + rows[j]["goal"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for j in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9,
                                 eos_token_id=eos, pad_token_id=eos[0])
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, t in zip(idx, texts):
            t = t.strip().strip('"').strip()
            steps = json.loads(rows[j]["messages"][2]["content"])["steps"]
            if keep_ok(rows[j]["goal"], t, steps):
                if len(examples) < 30:
                    examples.append({"from": rows[j]["goal"], "to": t})
                rows[j]["goal_original"] = rows[j]["goal"]
                rows[j]["goal"] = t
                rows[j]["messages"][1]["content"] = user_msg(t)
                rows[j]["british"] = "llm"
                ok += 1
            else:
                bad += 1
        print(json.dumps({"done": i + len(idx), "kept": ok, "rejected": bad}), flush=True)
    shutil.copy(src, a.mix / "train.orig.jsonl")
    with src.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.mix / "british.json").write_text(json.dumps({"model": a.base, "tried": len(cand), "kept": ok, "rejected": bad,
                                                    "examples": examples}, indent=1, ensure_ascii=False))
    print(json.dumps({"kept": ok, "rejected": bad}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
