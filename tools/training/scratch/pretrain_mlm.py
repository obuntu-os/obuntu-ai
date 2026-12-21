#!/usr/bin/env python3
"""Pretrain obuntu-enc from random init with masked-language modelling (bf16, NVIDIA GPU).

    CUDA_VISIBLE_DEVICES=0 nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python \
        tools/training/scratch/pretrain_mlm.py --data /root/obuntu-models/scratch \
        --out /root/obuntu-models/scratch/enc [--steps 60000] [--resume]

Data: corpus/{web,british,domain}.u16 from prepare_corpus.py. Each micro-batch is one of
  - domain lines (--domain_frac, 5 %): one Obuntu-domain line per row, padded;
  - British English windows (--british_frac, 20 %): 40 % GOV.UK / 60 % Hansard (Hansard only until
    govuk.u16 exists);
  - web windows (the rest): fineweb-edu.
Text windows are 128 tokens (70 %) or 12-64 tokens (30 %, matches how S1 inputs look). The web and
British streams may still be growing (or appear later) while training starts; they are re-mapped every 2,000 batches.
Masking: 30 % of real tokens (80 % [MASK] / 10 % random / 10 % kept); loss on masked tokens only.

GPU sharing: the 8 GB GPU is shared with a bigger job. This starts only when >= --need_mb MiB are free,
caps itself with torch.cuda.set_per_process_memory_fraction(--mem_frac) (default 0.18, ~1.5 GB), uses a
moderate micro-batch with gradient accumulation, and on a CUDA OOM saves a checkpoint and exits with
code 75 so the wrapper (gpu_wait.sh) waits and resumes. CPU: 4 torch threads. Only the latest
checkpoint is kept.
Logs: log.jsonl (step, loss, lr, tokens/s) in --out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from model import MLM, EncConfig, n_params  # noqa: E402
from gpu_meter import RunningMean, fused_adamw_kwargs  # noqa: E402

PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4
N_SPECIAL = 5


def pick_device(want: str) -> torch.device:   # copied from train_s1.py: NVIDIA only, never the iGPU
    if want == "cpu":
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise SystemExit("set CUDA_VISIBLE_DEVICES=0 (the NVIDIA card) or use --device cpu")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; use --device cpu")
    name = torch.cuda.get_device_name(0)
    upper = name.upper()
    if not any(tag in upper for tag in ("NVIDIA", "RTX", "TESLA", "QUADRO", "GEFORCE", "A100", "H100", "L4", "T4", "P100", "V100")):
        raise SystemExit(f"refusing non-NVIDIA device {name!r}")
    return torch.device("cuda:0")


def gpu_free_mb() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        used, total = (int(x) for x in out.splitlines()[0].split(","))
        return total - used
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return 0


class Batches:
    def __init__(self, root: pathlib.Path, vocab: int, seed: int):
        self.root = root
        self.calls = 0
        self.remap()
        dom = np.fromfile(root / "corpus/domain.u16", dtype=np.uint16)
        ends = np.flatnonzero(dom == SEP)
        starts = np.concatenate([[0], ends[:-1] + 1])
        self.dom_lines = [dom[s:e] for s, e in zip(starts, ends) if e > s]
        self.vocab = vocab
        self.rng = np.random.default_rng(seed)

    def remap(self):
        self.streams = {}
        for name in ("web", "hansard", "govuk"):
            p = self.root / f"corpus/{name}.u16"
            n = p.stat().st_size // 2 if p.exists() else 0
            self.streams[name] = np.memmap(p, dtype=np.uint16, mode="r", shape=(n,)) if n > 10_000 else None

    def web_batch(self, bs: int, L: int, name: str = "web"):
        self.calls += 1
        if self.calls % 2000 == 0:
            self.remap()
        src = self.streams.get(name)
        if src is None and name == "govuk":
            src = self.streams["hansard"]
        if src is None:
            src = self.streams["web"]
        offs = self.rng.integers(0, len(src) - L, size=bs)
        body = np.stack([src[o:o + L - 2] for o in offs]).astype(np.int64)
        ids = np.concatenate([np.full((bs, 1), CLS), body, np.full((bs, 1), SEP)], 1)
        return ids, np.ones_like(ids)

    def domain_batch(self, bs: int, max_len: int = 64):
        pick = self.rng.integers(0, len(self.dom_lines), size=bs)
        rows = [np.concatenate([[CLS], self.dom_lines[i][:max_len - 2], [SEP]]) for i in pick]
        L = max(len(r) for r in rows)
        ids = np.full((bs, L), PAD, dtype=np.int64)
        att = np.zeros((bs, L), dtype=np.int64)
        for k, r in enumerate(rows):
            ids[k, :len(r)] = r
            att[k, :len(r)] = 1
        return ids, att

    def mask(self, ids: np.ndarray, att: np.ndarray, rate: float):
        labels = np.full_like(ids, -100)
        cand = (att == 1) & (ids >= N_SPECIAL)
        sel = cand & (self.rng.random(ids.shape) < rate)
        labels[sel] = ids[sel]
        r = self.rng.random(ids.shape)
        out = ids.copy()
        out[sel & (r < 0.8)] = MASK
        rnd = sel & (r >= 0.8) & (r < 0.9)
        out[rnd] = self.rng.integers(N_SPECIAL, self.vocab, size=int(rnd.sum()))
        return out, labels

    def next(self, bs: int, domain_frac: float, british_frac: float, rate: float):
        u = self.rng.random()
        if u < domain_frac:
            ids, att = self.domain_batch(bs)
        else:
            name = "web"
            if u < domain_frac + british_frac:
                name = "govuk" if self.rng.random() < 0.4 else "hansard"
            L = int(self.rng.integers(12, 65)) if self.rng.random() < 0.3 else 128
            ids, att = self.web_batch(bs, L, name)
        x, y = self.mask(ids, att, rate)
        return torch.from_numpy(x), torch.from_numpy(att), torch.from_numpy(y)


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * step / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/enc"))
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=64, help="micro-batch (sequences)")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation: effective batch = bs * accum")
    ap.add_argument("--mem_frac", type=float, default=0.18)
    ap.add_argument("--need_mb", type=int, default=int(os.environ.get("NEED_MB", 1536)))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--mask_rate", type=float, default=0.3)
    ap.add_argument("--domain_frac", type=float, default=0.05)
    ap.add_argument("--british_frac", type=float, default=0.20)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1",
                    help="v1: Pre-LN GELU; v2: QK-Norm + Sandwich RMSNorm + SwiGLU + AttnRes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt_minutes", type=float, default=20)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop (with a checkpoint) after this long; 0 = no limit")
    ap.add_argument("--budget_hours", type=float, default=0,
                    help="if > 0: after 300 steps, set --steps so the whole run fits this many GPU hours")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    torch.set_num_threads(4)
    if device.type == "cuda":
        if gpu_free_mb() < a.need_mb:
            print(json.dumps({"event": "gpu_full", "free_mb": gpu_free_mb()}), flush=True)
            return 75
        if 0 < a.mem_frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    tok_vocab = json.loads((a.data / "tokenizer.json").read_text())["model"]["vocab"]
    cfg = EncConfig(vocab=len(tok_vocab), d=a.d, layers=a.layers, heads=a.heads, ffn=4 * a.d, arch=a.arch)
    model = MLM(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), eps=1e-6, **fused_adamw_kwargs(model.parameters()))
    step, tokens_seen, gpu_seconds = 0, 0, 0.0
    ck = a.out / "ckpt.pt"
    data = Batches(a.data, cfg.vocab, a.seed)
    if a.resume and ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, tokens_seen, gpu_seconds = st["step"], st["tokens"], st["gpu_seconds"]
        a.steps = st.get("total_steps", a.steps)
        a.budget_hours = 0
        data.rng = np.random.default_rng(a.seed + step)
        print(json.dumps({"event": "resumed", "step": step}), flush=True)
    fwd = torch.compile(model) if a.compile else model
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    print(json.dumps({"event": "start", "params": n_params(model), "encoder_params": n_params(model.enc),
                      "config": cfg.to_dict(), "steps": a.steps, "device": str(device),
                      "amp": str(amp_dtype).split(".")[-1] if device.type == "cuda" else "fp32"}), flush=True)

    def save(final=False):
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "tokens": tokens_seen,
              "gpu_seconds": gpu_seconds, "total_steps": a.steps, "config": cfg.to_dict(), "args": {k: str(v) for k, v in vars(a).items()}}
        tmp = a.out / "ckpt.tmp"
        torch.save(st, tmp)
        tmp.replace(ck)
        if final:
            torch.save({"encoder": model.enc.state_dict(), "config": cfg.to_dict(), "step": step,
                        "tokens": tokens_seen, "gpu_seconds": gpu_seconds}, a.out / "obuntu-enc.pt")

    logf = (a.out / "log.jsonl").open("a")
    t_start = t_ck = time.time()
    t_win, tok_win = time.time(), 0
    loss_win = RunningMean()   # GPU-side sum; read back only at the 500-step log
    model.train()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        n_tok = 0
        try:
            for _ in range(a.accum):
                x, att, y = data.next(a.bs, a.domain_frac, a.british_frac, a.mask_rate)
                n_tok += int(att.sum())      # count on the CPU tensor: no device sync
                if device.type == "cuda":     # pinned host memory -> async copy; no tokenising happens here
                    x, att, y = x.pin_memory(), att.pin_memory(), y.pin_memory()
                x, att, y = x.to(device, non_blocking=True), att.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    loss, _, _ = fwd(x, att, y)
                scaled = loss / a.accum
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            save()
            print(json.dumps({"event": "oom_pause", "step": step, "free_mb": gpu_free_mb()}), flush=True)
            return 75
        step += 1
        tokens_seen += n_tok
        tok_win += n_tok
        if step % 50 == 0:
            loss_win.update(loss.detach())
        if step % 500 == 0 or step == a.steps:
            dt = time.time() - t_win
            gpu_seconds += dt
            rec = {"step": step, "loss": round(loss_win.pop(), 4), "lr": round(opt.param_groups[0]["lr"], 6),
                   "tok_per_s": int(tok_win / dt), "tokens": tokens_seen, "gpu_h": round(gpu_seconds / 3600, 3),
                   "peak_mb": int(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0}
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            t_win, tok_win = time.time(), 0
        if a.budget_hours and step == 50:
            t_bench = time.time()
        if a.budget_hours and step == 350:
            per_step = (time.time() - t_bench) / 300
            a.steps = int(a.budget_hours * 3600 / per_step)
            a.budget_hours = 0
            print(json.dumps({"event": "budget", "s_per_step": round(per_step, 4), "steps": a.steps}), flush=True)
        if time.time() - t_ck > a.ckpt_minutes * 60:
            save()
            t_ck = time.time()
        if a.max_minutes and time.time() - t_start > a.max_minutes * 60:
            save(final=True)
            print(json.dumps({"event": "time_limit", "step": step}), flush=True)
            return 0
    save(final=True)
    print(json.dumps({"event": "done", "step": step, "tokens": tokens_seen, "gpu_h": round(gpu_seconds / 3600, 3)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
