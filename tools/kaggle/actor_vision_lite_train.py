#!/usr/bin/env python3
"""Kaggle GPU runner for Obuntu's ultra-lightweight English Vision Actor (`SmolVLM2-500M`).

Fine-tunes `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (Apache-2.0, ~500M total params ->
~350-450 MB total GGUF + mmproj) on openly licensed Linux desktop grounding data from
`ServiceNow/GroundCUA` (MIT), strictly excluding all 6 held-out eval apps (`Anki`, `Blender`,
`GIMP`, `Geany`, `Signal`, `VLC Media Player`). Never uses personal data or EVAL_ONLY sets.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
BUILD = pathlib.Path(os.environ.get("OBUNTU_BUILD_DIR", "/tmp/obuntu-build"))
OUT_DIR = WORK / "actor-vision-lite"
BASE_MODEL = os.environ.get("OBUNTU_VISION_LITE_BASE", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")

HELD_OUT_APPS = frozenset({"Anki", "Blender", "GIMP", "Geany", "Signal", "VLC Media Player"})

PIXELS_SYSTEM = (
    "You are Obuntu Pilot, operating an Ubuntu + Hyprland desktop. "
    "Use normalized 0..1000 coordinates (x, y) for clicks on the screenshot. "
    'Return ONE JSON object, e.g. {"action":"click","x":412,"y":310,"say":"Clicking Save"}.'
)

OWL_PROMPT = (
    "You are a GUI agent. Locate the screen element for this instruction and answer only "
    "with its click point as (x, y) in relative coordinates from 0 to 1000.\nInstruction: {instr}"
)

TRAIN_APPS = [
    "Audacity", "Calibre", "Chromium", "DBeaver", "Deluge", "Dolphin", "Evince", "FileZilla",
    "Firefox", "Gedit", "GNOME Calculator", "GNOME Calendar", "GNOME Clocks", "GNOME Files",
    "GNOME Settings", "GNOME System Monitor", "GNOME Terminal", "GNOME Text Editor",
    "Inkscape", "Kate", "Kdenlive", "KeePassXC", "Krita", "LibreOffice Calc",
    "LibreOffice Impress", "LibreOffice Writer", "Mousepad", "OBS Studio", "Okular",
    "OnlyOffice Document", "OnlyOffice Forms", "OnlyOffice Presentation", "OnlyOffice Spreadsheet",
    "Pinta", "qBittorrent", "Rhythmbox", "Shotcut", "Synaptic", "Thunar", "Thunderbird", "VSCode",
]


def clean_name(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    return s[:64]


def build_samples(gcua_dir: pathlib.Path, max_per_app: int = 35, targets_per_screen: int = 3) -> list[dict]:
    from PIL import Image

    rng = random.Random(42)
    samples: list[dict] = []
    data_root = gcua_dir / "data"
    if not data_root.is_dir():
        return samples
    for app_dir in sorted(data_root.iterdir()):
        if not app_dir.is_dir() or app_dir.name in HELD_OUT_APPS:
            continue
        files = sorted(app_dir.glob("*.json"))
        rng.shuffle(files)
        got = 0
        for jf in files:
            if got >= max_per_app:
                break
            try:
                ann = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not ann:
                continue
            img_path = gcua_dir / "images" / ann[0].get("image_path", "")
            if not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except OSError:
                continue
            if w < 200 or h < 200:
                continue
            els = []
            for a in ann:
                nm = clean_name(a.get("text", ""))
                bb = a.get("bbox")
                if not nm or not bb or len(bb) != 4:
                    continue
                x0, y0, x1, y1 = bb
                if x1 - x0 < 6 or y1 - y0 < 6 or x1 > w + 4 or y1 > h + 4:
                    continue
                els.append({"name": nm, "bbox": [x0, y0, x1, y1]})
            names = [e["name"].lower() for e in els]
            uniq = [e for e in els if names.count(e["name"].lower()) == 1]
            if len(uniq) < 3:
                continue
            rng.shuffle(uniq)
            for idx, tgt in enumerate(uniq[:targets_per_screen]):
                x0, y0, x1, y1 = tgt["bbox"]
                nx = max(0, min(1000, round((x0 + x1) / 2 / w * 1000)))
                ny = max(0, min(1000, round((y0 + y1) / 2 / h * 1000)))
                if idx % 2 == 0:
                    samples.append({
                        "image": str(img_path),
                        "system": PIXELS_SYSTEM,
                        "user": f"GOAL: Click {tgt['name']}\nReturn ONE JSON object for the next action.",
                        "answer": json.dumps(
                            {"action": "click", "x": nx, "y": ny, "say": f"Clicking {tgt['name'][:28]}"},
                            separators=(",", ":"),
                        ),
                    })
                else:
                    samples.append({
                        "image": str(img_path),
                        "system": None,
                        "user": OWL_PROMPT.format(instr=f"Click {tgt['name']}"),
                        "answer": f"({nx}, {ny})",
                    })
            got += 1
    rng.shuffle(samples)
    return samples


def main() -> int:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49", "peft>=0.13", "accelerate", "huggingface_hub", "num2words"],
        check=True,
    )
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    gcua_dir = BUILD / "GroundCUA"
    gcua_dir.mkdir(parents=True, exist_ok=True)
    # Download ONLY non-held-out apps (strictly excluding HELD_OUT_APPS)
    patterns = []
    for app in TRAIN_APPS:
        assert app not in HELD_OUT_APPS
        patterns.append(f"data/{app}/*.json")
        patterns.append(f"images/{app}/*.png")
    print(f"Downloading GroundCUA training subset ({len(TRAIN_APPS)} apps, held-out excluded)...", flush=True)
    snapshot_download(
        repo_id="ServiceNow/GroundCUA",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(gcua_dir),
        max_workers=8,
    )

    samples = build_samples(gcua_dir, max_per_app=30, targets_per_screen=3)
    print(f"Built {len(samples)} SmolVLM2-500M training examples", flush=True)
    if not samples:
        raise SystemExit("No training samples built from GroundCUA")

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    proc = AutoProcessor.from_pretrained(BASE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if not use_bf16:
        # GradScaler cannot unscale fp16 grads: keep the trainable LoRA weights in fp32.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.print_trainable_parameters()

    accum = 8
    lr = 1.5e-4
    max_steps = min(1200, max(1, len(samples) // accum))
    warmup = max(20, int(max_steps * 0.06))
    train_params = [p for p in model.parameters() if p.requires_grad]
    # fused AdamW: one multi-tensor kernel, no per-step host sync (needs every param on CUDA)
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01,
                            fused=bool(train_params) and all(p.is_cuda for p in train_params))
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, max_steps - warmup)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "log.jsonl"
    device = next(model.parameters()).device
    model.train()
    t0 = time.time()
    step = 0
    n_micro = 0
    loss_acc = torch.zeros((), dtype=torch.float64, device=device)   # GPU-side; read only at the log step

    for row in samples:
        if step >= max_steps or (time.time() - t0) > 600 * 60:
            break
        im = Image.open(row["image"]).convert("RGB")
        # Keep images crisp yet fast for 500M model
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024), Image.LANCZOS)
        msgs_prompt = []
        if row["system"]:
            msgs_prompt.append({"role": "system", "content": [{"type": "text", "text": row["system"]}]})
        msgs_prompt.append({
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": row["user"]}],
        })
        msgs_full = msgs_prompt + [{"role": "assistant", "content": [{"type": "text", "text": row["answer"]}]}]

        prompt_txt = proc.apply_chat_template(msgs_prompt, add_generation_prompt=True)
        full_txt = proc.apply_chat_template(msgs_full, add_generation_prompt=False)
        prompt_in = proc(text=prompt_txt, images=[im], return_tensors="pt")
        full_in = proc(text=full_txt, images=[im], return_tensors="pt")

        prompt_len = prompt_in["input_ids"].shape[1]
        pin = (lambda t: t.pin_memory()) if device.type == "cuda" else (lambda t: t)   # pinned -> async copy
        batch = {k: pin(v).to(device, non_blocking=True) for k, v in full_in.items()}
        ids = batch["input_ids"]
        # Vocab logits only for the answer tokens, not the ~1k image tokens + prompt.
        keep = ids.shape[1] - prompt_len + 1

        with torch.autocast("cuda", dtype=dtype):
            logits = model(**batch, logits_to_keep=keep).logits[:, :-1].float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, prompt_len:].reshape(-1))
        loss = ce / accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        loss_acc += ce.detach().double()
        n_micro += 1

        if n_micro % accum == 0:
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == max_steps:
                rec = {"step": step, "of": max_steps, "loss": round(float(loss_acc) / (accum * 25), 4),
                       "lr": round(cur_lr, 6), "min": round((time.time() - t0) / 60, 1)}
                print(json.dumps(rec), flush=True)
                with log_path.open("a") as lf:
                    lf.write(json.dumps(rec) + "\n")
                loss_acc.zero_()
            if step % 200 == 0:
                model.save_pretrained(OUT_DIR / "lora")

    model.save_pretrained(OUT_DIR / "lora")
    proc.save_pretrained(OUT_DIR / "lora")
    print(f"Saved SmolVLM2-500M vision-lite LoRA to {OUT_DIR / 'lora'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
