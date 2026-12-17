#!/usr/bin/env python3
"""Obuntu UI grounding LoRA for a small VLM. PREPARED, NOT RUN: it needs real Obuntu UI captures from a
disposable VM / CI runner (tools/datasets/gen_ui_grounding.py capture stage), not fixtures.

    CUDA_VISIBLE_DEVICES=0 nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python \
        tools/training/train_vlm_grounding.py --records DIR/records.jsonl [--records ...] \
        --base Qwen/Qwen3-VL-2B-Instruct --out /root/obuntu-models/vlm-grounding [--qlora]

Base: Qwen3-VL-2B-Instruct (Apache-2.0). Do NOT use Qwen2.5-VL-3B or its derivatives (Qwen Research
License, non-commercial). Target answer format = Pilot's pixel-mode jsonplan on the 0..1000 grid:
  {"action":"click","x":<point_norm x>,"y":<point_norm y>,"say":"Clicking <name>"}
OCR records train {"action":"done","text":"<text>"} so reading the screen uses the same parser.

8 GB RTX 2000: --qlora (4-bit NF4 base, LoRA r=16 on attention + MLP of the language model, vision tower
frozen), images resized to <= 1024 px long edge, batch 1 x grad-accum 16, gradient checkpointing,
bf16 compute. ~7.5 GB VRAM. Big runs (200k+ samples, 1280 px) go to a rented A100/H100 (see the plan).
Needs (venv): torch, transformers>=4.57, peft, bitsandbytes, accelerate, pillow.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys

MIN_RECORDS = 2000          # below this a fine-tune overfits; fixtures never qualify


def load_records(paths: list[pathlib.Path]) -> list[dict]:
    out = []
    for p in paths:
        meta = p.with_name("manifest.json")
        m = json.loads(meta.read_text()) if meta.is_file() else {}
        if (m.get("sandbox") or {}).get("fixture"):
            sys.exit(f"{p}: fixture data is for tests only")
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_dir"] = str(p.parent)
                out.append(r)
    return out


def to_chat(r: dict) -> tuple[str, str, str]:
    img = str(pathlib.Path(r["_dir"]) / r["image"])
    if r["task"] == "ocr":
        ans = json.dumps({"action": "done", "text": r["answer"], "say": "Read it"})
    else:
        x, y = r["target"]["point_norm"]
        ans = json.dumps({"action": "click", "x": x, "y": y, "say": f"Clicking {r['target']['name'][:40]}"})
    return img, r["instruction"], ans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=pathlib.Path, action="append", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-edge", type=int, default=1024)
    a = ap.parse_args(argv)
    recs = load_records(a.records)
    if len(recs) < MIN_RECORDS:
        sys.exit(f"only {len(recs)} records; capture more on a disposable VM first (need {MIN_RECORDS})")
    random.Random(7).shuffle(recs)
    held = [r for r in recs if hash(r["scene"]) % 10 == 0]          # whole scenes held out
    train = [r for r in recs if hash(r["scene"]) % 10 != 0]

    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or "NVIDIA" not in torch.cuda.get_device_name(0).upper():
        sys.exit("CUDA only on the NVIDIA card: set CUDA_VISIBLE_DEVICES=0")
    # the exact system prompt Pilot's LocalVisionPilot sends, so training and runtime match
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import obuntu_paths as _paths
    _paths.add_obuntu_lib()
    from computer.providers.jsonplan import PIXELS_SYSTEM
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if a.qlora else None
    proc = AutoProcessor.from_pretrained(a.base)
    model = AutoModelForImageTextToText.from_pretrained(a.base, quantization_config=q, torch_dtype=torch.bfloat16,
                                                        device_map={"": 0})
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    accum = 16
    for ep in range(a.epochs):
        model.train()
        for i, r in enumerate(train):
            img, instr, ans = to_chat(r)
            im = Image.open(img).convert("RGB")
            im.thumbnail((a.max_edge, a.max_edge))
            msgs = [{"role": "system", "content": [{"type": "text", "text": PIXELS_SYSTEM}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instr}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ans}]}]
            text = proc.apply_chat_template(msgs, tokenize=False)
            batch = proc(text=[text], images=[im], return_tensors="pt").to(0)
            labels = batch["input_ids"].clone()
            n_prompt = len(proc(text=[proc.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)],
                                images=[im])["input_ids"][0])
            labels[:, :n_prompt] = -100                     # learn only the answer
            loss = model(**batch, labels=labels).loss / accum
            loss.backward()
            if (i + 1) % accum == 0:
                opt.step()
                opt.zero_grad()
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out / "lora")
    (a.out / "split.json").write_text(json.dumps({"train": len(train), "heldout": len(held)}))
    print(f"saved LoRA to {a.out/'lora'}; score held-out scenes with tools/datasets/gen_eval.py "
          "(responder loopback:<llama-server url>) after merging + GGUF conversion")
    return 0


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
