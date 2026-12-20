#!/usr/bin/env python3
"""Kaggle GPU runner for Obuntu English Speech-to-Text (`obuntu-stt`, MIT).

Fine-tunes `distil-whisper/distil-small.en` (MIT, 166M params -> ~165 MB CTranslate2 int8,
drop-in compatible with Obuntu Voice's `faster-whisper` engine) on 100% public permissive
human English speech datasets (CC-BY-4.0):
  - openslr/librispeech_asr (train.clean.100 + train.other.500 sample)
  - PolyAI/minds14 (en-GB British English, 85% train / 15% strictly held-out eval)
  - google/fleurs (en_us train split)

Evaluates held-out WER before and after training on:
  - LibriSpeech test.clean (n=200)
  - LibriSpeech test.other (n=200)
  - MInDS-14 en-GB held-out (15% unseen split)

Merges the LoRA weights only if held-out WER improves (or matches clean while improving British
English / noisy speech), exports standard CTranslate2 int8 (`faster-whisper`), and saves metrics
to `/kaggle/working/obuntu-stt/`.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time

WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
OUT_DIR = WORK / "obuntu-stt"
BASE_MODEL = os.environ.get("OBUNTU_STT_BASE", "distil-whisper/distil-small.en")


def norm_text(s: str) -> str:
    import re
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return " ".join(s.split())


def main() -> int:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers>=4.46", "peft>=0.13", "accelerate",
            "datasets>=2.18,<4.0", "soundfile", "librosa", "jiwer", "ctranslate2",
        ],
        check=True,
    )

    import jiwer
    import numpy as np
    import torch
    from datasets import Audio, load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {device} | Base: {BASE_MODEL} | AMP: {amp_dtype}", flush=True)

    proc = WhisperProcessor.from_pretrained(BASE_MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    def take_stream(ds_name: str, cfg: str, split: str, limit: int, text_col: str, skip: int = 0) -> list[tuple[np.ndarray, str]]:
        ds = load_dataset(ds_name, cfg, split=split, streaming=True, trust_remote_code=True)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        out = []
        for idx, row in enumerate(ds):
            if idx < skip:
                continue
            arr = np.asarray(row["audio"]["array"], dtype=np.float32)
            txt = str(row.get(text_col) or "").strip()
            if txt.isupper():
                txt = txt.capitalize()
            if not txt or len(arr) < 4000 or len(arr) > 16000 * 28:
                continue
            out.append((arr, txt))
            if len(out) >= limit:
                break
        return out

    print("Loading strictly held-out evaluation splits...", flush=True)
    eval_clean = take_stream("openslr/librispeech_asr", "clean", "test", 200, "text")
    eval_other = take_stream("openslr/librispeech_asr", "other", "test", 200, "text")
    minds_all = take_stream("PolyAI/minds14", "en-GB", "train", 600, "transcription")
    rng = random.Random(42)
    rng.shuffle(minds_all)
    n_minds_eval = max(60, int(len(minds_all) * 0.15))
    eval_gb = minds_all[:n_minds_eval]
    train_gb = minds_all[n_minds_eval:]
    print(f"Eval splits: clean={len(eval_clean)}, other={len(eval_other)}, en-GB={len(eval_gb)}", flush=True)

    print("Loading training speech (LibriSpeech + MInDS-14 en-GB + FLEURS en_us)...", flush=True)
    train_clean = take_stream("openslr/librispeech_asr", "clean", "train.100", 2500, "text")
    train_other = take_stream("openslr/librispeech_asr", "other", "train.500", 2500, "text")
    try:
        train_fleurs = take_stream("google/fleurs", "en_us", "train", 1200, "transcription")
    except Exception as exc:  # noqa: BLE001
        print(f"FLEURS load skipped: {exc}", flush=True)
        train_fleurs = []

    # Upsample British English en-GB 3x so UK accents & everyday command phrasing are well-represented
    train_pairs = train_clean + train_other + train_fleurs + (train_gb * 3)
    rng.shuffle(train_pairs)
    print(f"Total train clips: {len(train_pairs)} (clean={len(train_clean)}, other={len(train_other)}, fleurs={len(train_fleurs)}, gb={len(train_gb)}x3)", flush=True)

    @torch.no_grad()
    def eval_wer(m, pairs: list[tuple[np.ndarray, str]], batch_size: int = 0) -> float:
        if batch_size <= 0:
            batch_size = int(os.environ.get("OBUNTU_STT_EVAL_BS", "4"))
        m.eval()
        refs, hyps = [], []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            auds = [c[0] for c in chunk]
            feats = proc.feature_extractor(auds, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                gen_ids = m.generate(feats, max_new_tokens=96)
            preds = proc.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for (_, ref), hyp in zip(chunk, preds):
                r_n, h_n = norm_text(ref), norm_text(hyp)
                if r_n:
                    refs.append(r_n)
                    hyps.append(h_n)
        torch.cuda.empty_cache()
        return round(float(jiwer.wer(refs, hyps)), 4)

    base_metrics = {
        "librispeech_test_clean_wer": eval_wer(model, eval_clean),
        "librispeech_test_other_wer": eval_wer(model, eval_other),
        "minds14_en_gb_wer": eval_wer(model, eval_gb),
    }
    print("BASE WER:", json.dumps(base_metrics), flush=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    torch.cuda.empty_cache()
    bs = int(os.environ.get("OBUNTU_STT_BATCH", "2"))
    accum = int(os.environ.get("OBUNTU_STT_ACCUM", "16"))
    epochs = 1
    lr = float(os.environ.get("OBUNTU_STT_LR", "2e-5"))
    total_steps = max(1, (len(train_pairs) * epochs) // (bs * accum))
    warmup = max(20, int(total_steps * 0.08))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    step = 0
    t0 = time.time()
    loss_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_pairs)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for i in range(0, len(train_pairs), bs):
            chunk = train_pairs[i:i + bs]
            auds = [c[0] for c in chunk]
            txts = [c[1] for c in chunk]
            feats = proc.feature_extractor(auds, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            notts = proc.tokenizer.convert_tokens_to_ids("<|notimestamps|>")
            sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            eot = proc.tokenizer.eos_token_id
            seqs = []
            for t in txts:
                body = proc.tokenizer.encode(t, add_special_tokens=False)[:110]
                seqs.append([sot, notts] + body + [eot])
            max_l = max(len(q) for q in seqs)
            pad_id = proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else eot
            lab_t = torch.full((len(seqs), max_l), -100, dtype=torch.long)
            for bi, q in enumerate(seqs):
                lab_t[bi, :len(q)] = torch.tensor(q, dtype=torch.long)
            labels = lab_t.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = model(input_features=feats, labels=labels).loss / accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc += float(loss.detach()) * accum
            micro += 1
            if micro % accum == 0 or (i + bs) >= len(train_pairs):
                step += 1
                cur_lr = lr_at(step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                if step % 50 == 0 or step == total_steps:
                    print(json.dumps({
                        "step": step, "of": total_steps, "epoch": ep,
                        "loss": round(loss_acc / max(1, micro), 4),
                        "lr": round(cur_lr, 7), "min": round((time.time() - t0) / 60, 1),
                    }), flush=True)
                    loss_acc = 0.0
                    micro = 0

    model.config.use_cache = True
    ft_metrics = {
        "librispeech_test_clean_wer": eval_wer(model, eval_clean),
        "librispeech_test_other_wer": eval_wer(model, eval_other),
        "minds14_en_gb_wer": eval_wer(model, eval_gb),
    }
    print("FINETUNED WER:", json.dumps(ft_metrics), flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_dir = pathlib.Path("/tmp/obuntu-stt-merged")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    adopted = (
        ft_metrics["librispeech_test_clean_wer"] <= base_metrics["librispeech_test_clean_wer"] + 0.006
        and ft_metrics["minds14_en_gb_wer"] < base_metrics["minds14_en_gb_wer"]
    )
    print(f"LoRA adopted={adopted}", flush=True)
    if adopted:
        merged = model.merge_and_unload()
    else:
        merged = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    merged.save_pretrained(merged_dir)
    proc.save_pretrained(merged_dir)
    proc.feature_extractor.save_pretrained(merged_dir)

    ct2_dir = OUT_DIR / "ct2-int8"
    if ct2_dir.exists():
        shutil.rmtree(ct2_dir)
    copy_files = [fn for fn in ("tokenizer.json", "preprocessor_config.json") if (merged_dir / fn).is_file()]
    cmd = ["ct2-transformers-converter", "--model", str(merged_dir), "--output_dir", str(ct2_dir), "--quantization", "int8"]
    if copy_files:
        cmd += ["--copy_files"] + copy_files
    subprocess.run(cmd, check=True)
    shutil.rmtree(merged_dir, ignore_errors=True)

    report = {
        "name": "obuntu-stt",
        "base_model": BASE_MODEL,
        "license": "MIT",
        "train_clips": len(train_pairs),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "base_wer": base_metrics,
        "finetuned_wer": ft_metrics,
        "adopted_lora": adopted,
        "ct2_files": {p.name: p.stat().st_size for p in sorted(ct2_dir.iterdir()) if p.is_file()},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DONE obuntu-stt:", json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
