#!/usr/bin/env python3
"""Score screen-grounding models on Obuntu's own screenshots ("click the X button").

    eval_grounding.py --model mage|owl --path /root/obuntu-models/base/<dir> \
        --data /root/obuntu-models/data/grounding/<capture>/records.jsonl --limit 300 --out result.json

A hit = the predicted click lands inside the target's box (+ a few pixels of slack).
Reports overall accuracy, accuracy per theme and per role, and latency. Records are
sampled evenly across scenes with a fixed seed so every model sees the same items.
Runs on the NVIDIA GPU only; 4-bit loading (--bits 4) keeps 4B models inside 8 GB.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time

SLACK_PX = 6

MAGE_SYSTEM = """You are a multi-purpose intelligent assistant. Based on my requests, you can use tools to help me complete various tasks.

# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer screen.", "parameters": {"properties": {"action": {"description": "* `click`: Click the left mouse button at a specified (x, y) coordinate on the screen.\\n* `terminate`: Terminate the current task.", "enum": ["click", "terminate"], "type": "string"}, "coordinate": {"description": "(x, y): the x and y coordinates in [0, 999].", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For every step, reply in EXACTLY this format with NO suffix:

<think>
your reasoning
</think>

Action: one short imperative sentence describing the next move.

<tool_call>
{"name": "example_function_name", "arguments": {"example_parameter_1": "value_1"}}
</tool_call>

Rules:
- The screen's resolution is 1000x1000. Coordinates are in [0, 999] range.
- Be brief: one sentence for Action.
- Do not output anything after the last tool call."""

OWL_PROMPT = ("You are a GUI agent. Locate the screen element for this instruction and answer only with its "
              "click point as (x, y) in relative coordinates from 0 to 1000.\nInstruction: {instr}")


def sample(records: list[dict], limit: int, seed: int = 7) -> list[dict]:
    rows = [r for r in records if r.get("task") == "ground" and r.get("target", {}).get("bbox")]
    by_scene = collections.defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)
    rng = random.Random(seed)
    for v in by_scene.values():
        rng.shuffle(v)
    out, i = [], 0
    scenes = sorted(by_scene)
    while len(out) < limit and any(by_scene.values()):
        s = scenes[i % len(scenes)]
        if by_scene[s]:
            out.append(by_scene[s].pop())
        i += 1
        if i > limit * len(scenes) + len(rows):
            break
    return out


def parse_point(text: str, w: int, h: int, scale: float) -> tuple[float, float] | None:
    """Last (x, y) in the reply, mapped from the model's [0, scale] grid to pixels."""
    m = re.findall(r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    if not m:
        m = re.findall(r"\(?\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?\)?", text)
    if not m:
        return None
    x, y = (float(v) for v in m[-1])
    return x / scale * w, y / scale * h


def hit(pt, bbox) -> bool:
    if pt is None:
        return False
    x0, y0, x1, y1 = bbox
    return x0 - SLACK_PX <= pt[0] <= x1 + SLACK_PX and y0 - SLACK_PX <= pt[1] <= y1 + SLACK_PX


class Runner:
    def __init__(self, kind: str, path: str, bits: int, max_pixels: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.kind = torch, kind
        kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
        if bits == 4:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        remote = kind == "mage"
        if remote:
            # Mage-VL-Cowork's checkpoint uses the older flat names (model.layers.*, visual.*); newer
            # transformers nest them (model.language_model.*, model.visual.*). Without this mapping every
            # weight is "missing" and gets freshly initialised.
            kw["key_mapping"] = {r"^model\.(?!language_model\.|visual\.)": "model.language_model.",
                                 r"^visual\.": "model.visual."}
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=remote, max_pixels=max_pixels)
        if remote:
            from transformers import AutoModelForCausalLM
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, **kw).eval()
            except (ValueError, KeyError):
                self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **kw).eval()
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()

    def ask(self, image_path: str, instruction: str) -> str:
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        if self.kind == "mage":
            msgs = [{"role": "system", "content": [{"type": "text", "text": MAGE_SYSTEM}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
            max_new = 384
        else:
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": OWL_PROMPT.format(instr=instruction)}]}]
            max_new = 48
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = self.proc(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        if self.kind == "mage":
            inputs.pop("mm_token_type_ids", None)   # newer processors add it; Mage's own code predates it
            # Mage's vision RoPE wants explicit [t, h, w] per patch in row-major order (its SGLang
            # harness builds them; the stock Qwen2-VL processor does not)
            pos = []
            for t, h, w in inputs["image_grid_thw"].tolist():
                tt, hh, ww = self.torch.meshgrid(self.torch.arange(t), self.torch.arange(h), self.torch.arange(w),
                                                 indexing="ij")
                pos.append(self.torch.stack([tt, hh, ww], dim=-1).reshape(-1, 3))
            inputs["patch_positions"] = self.torch.cat(pos).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mage", "owl"], required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--bits", type=int, choices=[4, 16], default=16)
    ap.add_argument("--max-pixels", type=int, default=1920 * 1080)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    records = [json.loads(l) for l in open(a.data)]
    items = sample(records, a.limit)
    root = os.path.dirname(os.path.abspath(a.data))
    run = Runner(a.model, a.path, a.bits, a.max_pixels)
    scale = 1000.0
    rows, t_all = [], []
    for n, r in enumerate(items, 1):
        t0 = time.time()
        reply = run.ask(os.path.join(root, r["image"]), r["instruction"])
        t_all.append(time.time() - t0)
        pt = parse_point(reply, r["width"], r["height"], scale)
        ok = hit(pt, r["target"]["bbox"])
        rows.append({"id": r["id"], "ok": ok, "pt": pt, "theme": r["theme"], "role": r["target"].get("role"),
                     "reply": reply[-300:]})
        if n % 25 == 0:
            print(json.dumps({"done": n, "acc": round(sum(x["ok"] for x in rows) / n, 3),
                              "s_per_item": round(sum(t_all) / n, 2)}), flush=True)

    def acc(key):
        d = collections.defaultdict(list)
        for x in rows:
            d[x[key]].append(x["ok"])
        return {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(d.items(), key=lambda kv: -len(kv[1]))}

    res = {"model": a.model, "path": a.path, "bits": a.bits, "n": len(rows),
           "accuracy": round(sum(x["ok"] for x in rows) / max(1, len(rows)), 4),
           "unparsed": sum(x["pt"] is None for x in rows),
           "s_per_item": round(sum(t_all) / max(1, len(t_all)), 3),
           "by_theme": acc("theme"), "by_role": acc("role"), "items": rows}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
