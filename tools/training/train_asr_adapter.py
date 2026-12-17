#!/usr/bin/env python3
"""Per-user ASR adapter ("Train Obuntu on my voice"). PREPARED, NOT RUN: it needs the person's own
opt-in enrolment recordings (~/.local/share/obuntu/voice-adapt/, see tools/datasets/voice_adapt.py).

    CUDA_VISIBLE_DEVICES=0 nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python \
        tools/training/train_asr_adapter.py --store ~/.local/share/obuntu/voice-adapt \
        --base openai/whisper-small [--device cuda|cpu] [--min-gain 0.10]

Method: LoRA (r=8, alpha=16, dropout 0.05) on Whisper's attention projections (q,k,v,o in encoder
top-4 + all decoder layers). Train on takes with status "ok" whose prompt split is "train"
(+ opted-in corrections); evaluate WER on the held-out prompts before and after. The adapter is written
to adapters/<timestamp>/ and adopted (adapters/current -> it) ONLY if relative WER improves by
>= --min-gain; the previous "current" is kept for one-click rollback.

Needs (venv only): torch, transformers, peft, jiwer, soundfile. Never touches the microphone.
CUDA only on the NVIDIA card (CUDA_VISIBLE_DEVICES=0 and name checked), else CPU. Never the Intel iGPU.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
import voice_adapt as V  # noqa: E402

MIN_TRAIN_SECONDS = 180      # ~3 minutes of clean speech before an adapter is worth training


def load_pairs(store: pathlib.Path) -> tuple[list[tuple[pathlib.Path, str]], list[tuple[pathlib.Path, str]]]:
    prompts = {p["id"]: p for p in V.read_prompts(store / "prompts.jsonl")}
    latest: dict[str, dict] = {}
    for ln in (store / "takes.jsonl").read_text().splitlines():
        if ln.strip():
            t = json.loads(ln)
            latest[t["id"]] = t
    train, held = [], []
    for pid, t in latest.items():
        if t["status"] != "ok" or pid not in prompts:
            continue
        pair = (store / t["wav"], prompts[pid]["text"])
        (held if prompts[pid]["split"] == "heldout" else train).append(pair)
    corr = store / "corrections.jsonl"
    if corr.is_file():
        for ln in corr.read_text().splitlines():
            if ln.strip():
                c = json.loads(ln)
                train.append((store / c["wav"], c["corrected"]))
    return train, held


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=pathlib.Path, default=V.ADAPT_DIR)
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--min-gain", type=float, default=0.10)
    a = ap.parse_args(argv)
    if not (a.store / "takes.jsonl").is_file():
        sys.exit("no enrolment recordings yet: run 'Train Obuntu on my voice' first (opt-in)")
    train, held = load_pairs(a.store)
    secs = sum(V.check_wav(w)["seconds"] for w, _ in train)
    if secs < MIN_TRAIN_SECONDS or len(held) < 8:
        sys.exit(f"not enough speech yet ({secs:.0f}s train, {len(held)} held-out takes)")

    import jiwer
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if a.device == "cuda":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or "NVIDIA" not in torch.cuda.get_device_name(0).upper():
            sys.exit("CUDA only on the NVIDIA card: set CUDA_VISIBLE_DEVICES=0, or use --device cpu")
    dev = torch.device("cuda:0" if a.device == "cuda" else "cpu")
    proc = WhisperProcessor.from_pretrained(a.base)
    model = WhisperForConditionalGeneration.from_pretrained(a.base).to(dev)

    def wer(m, pairs) -> float:
        m.eval()
        hyp, ref = [], []
        with torch.no_grad():
            for w, text in pairs:
                audio, sr = sf.read(str(w))
                feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features.to(dev)
                ids = m.generate(feats, language="en", task="transcribe", max_new_tokens=64)
                hyp.append(proc.batch_decode(ids, skip_special_tokens=True)[0].lower().strip(" ."))
                ref.append(text.lower())
        return float(jiwer.wer(ref, hyp))

    before = wer(model, held)
    n_enc = model.config.encoder_layers
    targets = [f"model.encoder.layers.{i}.self_attn.{p}" for i in range(n_enc - 4, n_enc) for p in ("q_proj", "k_proj", "v_proj", "out_proj")]
    targets += [f"model.decoder.layers.{i}.{blk}.{p}" for i in range(model.config.decoder_layers)
                for blk in ("self_attn", "encoder_attn") for p in ("q_proj", "k_proj", "v_proj", "out_proj")]
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=targets))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(a.epochs):
        model.train()
        for w, text in train:
            audio, sr = sf.read(str(w))
            feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features.to(dev)
            labels = proc.tokenizer(text, return_tensors="pt").input_ids.to(dev)
            loss = model(input_features=feats, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = wer(model, held)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = V.ensure_store(a.store) / "adapters" / ts
    model.save_pretrained(out)
    gain = (before - after) / max(before, 1e-6)
    adopted = gain >= a.min_gain
    (out / "eval.json").write_text(json.dumps({"base": a.base, "wer_before": before, "wer_after": after,
                                               "relative_gain": gain, "adopted": adopted, "train_seconds": secs}))
    if adopted:
        cur = a.store / "adapters/current"
        prev = os.readlink(cur) if cur.is_symlink() else ""
        tmp = cur.with_name("current.tmp")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(ts)
        tmp.replace(cur)
        (out / "previous").write_text(prev)
    print(json.dumps({"wer_before": before, "wer_after": after, "adopted": adopted}))
    return 0


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
