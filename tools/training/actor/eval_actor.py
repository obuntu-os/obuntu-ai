#!/usr/bin/env python3
"""Score the base model and the actor v0 adapter, same items, same prompts.

    flock ~/obuntu-models/gpu.lock env CUDA_VISIBLE_DEVICES=0 \
      /root/obuntu-models/venv/bin/python tools/training/actor/eval_actor.py --suite SUITE [--adapter DIR] --out FILE

Suites
  obuntu-native   EVAL_ONLY Obuntu grounding set, the base model's own click prompt (this is the 86.7% number)
  obuntu-actor    same items, Pilot's pixel-mode actor prompt (JSON action with x,y on a 0..1000 grid)
  public-native   GroundCUA apps never trained on (HELD_OUT_APPS), native prompt
  public-elements GroundCUA held-out apps, element-list prompt, text only: is the right element id chosen
  gym-steps       Gym eval.jsonl (EVAL_ONLY, held-out families): next-action accuracy on the steps that map to a
                  Pilot action (set, open_url, open_app, focus_window, wait) plus `done` after fully mapped tasks

Nothing here is used for training. A hit on a click is "inside the target box (+6 px)" exactly as eval_grounding.py.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import pathlib
import re
import sys
import time
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import actor_data as AD  # noqa: E402
import eval_grounding as EG  # noqa: E402
from computer.providers.jsonplan import extract_json  # noqa: E402  (path set by actor_data)

BASE = "/root/obuntu-models/base/GUI-Owl-1.5-2B"
CAPTURE = "/root/obuntu-models/data/grounding/cap-20261215-223635/records.jsonl"


class Model:
    def __init__(self, adapter: str | None, max_pixels: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(BASE, max_pixels=max_pixels)
        m = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
        self.model = m.eval()

    def ask(self, system: str | None, user: str, image: str | None, max_new: int = 96) -> str:
        from PIL import Image
        msgs = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        content = [{"type": "text", "text": user}]
        kw = {}
        if image:
            content = [{"type": "image"}] + content
            kw = {"images": [Image.open(image).convert("RGB")]}
        msgs.append({"role": "user", "content": content})
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inp = self.proc(text=[text], return_tensors="pt", **kw).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class ServerModel:
    """The same prompts through a running llama-server (OpenAI-compatible), i.e. the GGUF that ships."""

    def __init__(self, url: str):
        self.url = url.rstrip("/") + "/chat/completions"

    def ask(self, system: str | None, user: str, image: str | None, max_new: int = 96) -> str:
        content: Any = user
        if image:
            data = base64.b64encode(pathlib.Path(image).read_bytes()).decode()
            content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                       {"type": "text", "text": user}]
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"messages": msgs, "max_tokens": max_new, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""


def parse_json(text: str) -> dict | None:
    """Pilot's own JSON extraction, so the score matches what production accepts.

    A non-greedy brace regex stops at a brace inside a string and rejects valid replies such as
    {"action":"click","x":409,"y":276,"say":"Clicking Slack (Flathub}"}.
    """
    return extract_json(text)


def point_from(text: str, w: int, h: int) -> tuple[float, float] | None:
    d = parse_json(text)
    if d and "x" in d and "y" in d:
        try:
            return float(d["x"]) / 1000 * w, float(d["y"]) / 1000 * h
        except (TypeError, ValueError):
            return None
    return EG.parse_point(text, w, h, 1000.0)


def suite_obuntu(m: Model, actor_prompt: bool, limit: int) -> dict:
    items = EG.sample([json.loads(l) for l in open(CAPTURE)], limit)
    root = os.path.dirname(CAPTURE)
    rows = []
    for r in items:
        img = os.path.join(root, r["image"])
        if actor_prompt:
            reply = m.ask(AD.PIXELS_SYSTEM, AD.user_prompt(r["instruction"], "<screen untrusted>\nACTIVE WINDOW: none\n</screen>",
                                                            [], True), img)
        else:
            reply = m.ask(None, AD.OWL_PROMPT.format(instr=r["instruction"]), img, 48)
        pt = point_from(reply, r["width"], r["height"])
        rows.append({"id": r["id"], "ok": EG.hit(pt, r["target"]["bbox"]), "parsed": pt is not None,
                     "role": r["target"].get("role"), "reply": reply[-160:]})
    return summarize(rows, by="role")


def suite_public_native(m: Model, path: pathlib.Path) -> dict:
    rows = []
    for ln in open(path):
        r = json.loads(ln)
        reply = m.ask(r["system"], r["user"], r["image"], 48)
        from PIL import Image
        with Image.open(r["image"]) as im:
            w, h = im.size
        pt = point_from(reply, w, h)
        x0, y0, x1, y1 = (v / 1000 * s for v, s in zip(r["box_norm"], (w, h, w, h)))
        rows.append({"ok": EG.hit(pt, [x0, y0, x1, y1]), "parsed": pt is not None, "role": r["src"], "reply": reply[-120:]})
    return summarize(rows, by="role")


def suite_public_elements(m: Model, path: pathlib.Path) -> dict:
    rows = []
    for ln in open(path):
        r = json.loads(ln)
        if not r:
            continue
        reply = m.ask(r["system"], r["user"], None, 64)
        d = parse_json(reply) or {}
        rows.append({"ok": d.get("action") == "click" and d.get("element_id") == r["gold_elem"],
                     "parsed": bool(d), "role": r["src"], "reply": reply[-120:]})
    return summarize(rows, by="role")


def same_arg(gold: dict, got: dict) -> bool:
    a = gold["action"]
    if got.get("action") != a:
        return False
    norm = lambda s: re.sub(r"^https?://(www\.)?|/+$", "", str(s or "").strip().lower())  # noqa: E731
    if a == "set":
        return str(got.get("capability", "")).lower() == gold["capability"].lower() and \
            str(got.get("value", "")).lower().strip() == gold["value"].lower().strip()
    if a == "open_url":
        return norm(got.get("text") or got.get("url")) == norm(gold["text"])
    if a in ("open_app", "focus_window"):
        return str(got.get("target") or got.get("text") or "").lower().strip() == gold["target"].lower()
    return True                                        # wait / done: the action itself is the answer


def suite_gym(m: Model) -> dict:
    rows = []
    for r in AD.gym_steps(AD.GYM / "eval.jsonl"):
        reply = m.ask(r["system"], r["user"], None, 96)
        d = parse_json(reply) or {}
        rows.append({"ok": same_arg(r["gold"], d), "type_ok": d.get("action") == r["gold"]["action"],
                     "parsed": bool(d), "role": r["gold"]["action"], "reply": reply[-140:], "task": r["task"]})
    out = summarize(rows, by="role")
    out["type_accuracy"] = round(sum(x["type_ok"] for x in rows) / max(1, len(rows)), 4)
    nw = [x for x in rows if x["role"] != "wait"]
    out["accuracy_excluding_wait"] = round(sum(x["ok"] for x in nw) / max(1, len(nw)), 4)
    out["n_excluding_wait"] = len(nw)
    return out


def summarize(rows: list[dict], by: str) -> dict:
    d = collections.defaultdict(list)
    for x in rows:
        d[x[by]].append(x["ok"])
    return {"n": len(rows), "accuracy": round(sum(x["ok"] for x in rows) / max(1, len(rows)), 4),
            "unparsed": sum(not x["parsed"] for x in rows),
            "by": {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(d.items(), key=lambda kv: -len(kv[1]))},
            # per-item records for tools/bench/compare_runs.py and promotion_gate.py
            "items": [{"i": i, "key": str(x.get("id") or x.get("task") or x[by]), "hit": int(x["ok"]),
                       "parsed": int(x["parsed"]), "reply": x["reply"]}
                      for i, x in enumerate(rows)],
            "sample_wrong": [x["reply"] for x in rows if not x["ok"]][:6]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, nargs="+",
                    choices=["obuntu-native", "obuntu-actor", "public-native", "public-elements", "gym-steps"])
    ap.add_argument("--adapter")
    ap.add_argument("--server", help="score a running llama-server (http://127.0.0.1:PORT/v1) instead of the HF model")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--data", type=pathlib.Path, default=AD._paths.models_dir() / "actor-v0/data")
    ap.add_argument("--out", required=True, help="directory; one <suite>.json per suite")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    m: Any = ServerModel(a.server) if a.server else Model(a.adapter, 1920 * 1080)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for suite in a.suite:
        t0 = time.time()
        if suite == "obuntu-native":
            res = suite_obuntu(m, False, a.limit)
        elif suite == "obuntu-actor":
            res = suite_obuntu(m, True, a.limit)
        elif suite == "public-native":
            res = suite_public_native(m, a.data / "val_public_native.jsonl")
        elif suite == "public-elements":
            res = suite_public_elements(m, a.data / "val_public_elements.jsonl")
        else:
            res = suite_gym(m)
        res.update({"suite": suite, "adapter": a.adapter, "base": a.server or BASE, "seconds": round(time.time() - t0)})
        (out / f"{suite}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k not in ("sample_wrong", "by", "items")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
