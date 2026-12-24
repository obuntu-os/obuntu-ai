#!/usr/bin/env python3
"""Train Obuntu's text recogniser (CRNN+CTC) on teacher-checked real crops + synthetic UI text; export ONNX.

    flock ~/obuntu-models/gpu.lock train.py train --real DIR --val DIR [--val-synth] --out DIR --minutes 25
    train.py export --ckpt best.pt --out obuntu-ocr-rec-v1.onnx
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/training: gpu_meter
from crops import CHARSET, H  # noqa: E402
from evalrec import edit  # noqa: E402
from gpu_meter import fused_adamw_kwargs  # noqa: E402

C2I = {c: i + 1 for i, c in enumerate(CHARSET)}
MEAN, STD = 0.5, 0.5


def encode(t: str) -> list[int]:
    return [C2I[c] for c in t if c in C2I]


def norm(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.float32) / 255.0 - MEAN) / STD


def augment(a: np.ndarray, rng: random.Random) -> np.ndarray:
    from PIL import Image
    x = a
    if rng.random() < 0.55:     # horizontal rescale (font width / screen scale variety; gentler on wide lines for CTC)
        lo, hi = (0.85, 1.15) if x.shape[1] > 200 else (0.75, 1.30)
        w = max(8, int(x.shape[1] * rng.uniform(lo, hi)))
        x = np.asarray(Image.fromarray(x).resize((min(w, 320), H), Image.BICUBIC))
    if rng.random() < 0.28:     # blur by down/up scale
        k = rng.choice((0.5, 0.65, 0.8))
        im = Image.fromarray(x)
        im = im.resize((max(8, int(x.shape[1] * k)), max(8, int(H * k))), Image.BILINEAR).resize((x.shape[1], H), Image.BICUBIC)
        x = np.asarray(im)
    if rng.random() < 0.25 and x.shape[1] < 316:   # loose detector margin jitter (edge-replicated)
        pl, pr = rng.randint(0, 4), rng.randint(0, 4)
        if pl or pr:
            x = np.pad(x, ((0, 0), (pl, pr)), mode="edge")[:, :320]
    elif rng.random() < 0.15 and x.shape[1] > 24:  # tight detector jitter (<=1px so boundary glyphs stay intact)
        cut_l, cut_r = rng.randint(0, 1), rng.randint(0, 1)
        if cut_l or cut_r:
            x = x[:, cut_l: x.shape[1] - cut_r]
    if rng.random() < 0.20:                        # tiny vertical shift (1px top/bottom box jitter)
        dy = rng.choice((-1, 1))
        x = np.pad(x, ((1, 1), (0, 0)), mode="edge")[1 + dy: 1 + dy + H, :]
    x = x.astype(np.float32)
    if rng.random() < 0.3:     # polarity flip (dark/light theme)
        x = 255 - x
    if rng.random() < 0.65:     # contrast / brightness
        x = (x - 128) * rng.uniform(0.45, 1.25) + 128 + rng.uniform(-45, 45)
    if rng.random() < 0.35:
        x = x + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(1, 8), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def _hard_index(real, rng: random.Random, hard, hard_len, p_hard: float) -> int:
    n_hard = int(hard_len[0]) if hard_len is not None else (len(hard) if hard is not None else 0)
    if n_hard > 0 and rng.random() < p_hard:
        return int(hard[rng.randrange(n_hard)])
    # wide / punctuated lines are the held-out error modes; oversample them from TRAIN only
    if real and rng.random() < 0.30:
        i = rng.randrange(len(real))
        a, t, _ = real[i]
        if a.shape[1] >= 160 or any(c in t for c in ".,;:!?/\\@_-+"):
            return i
        return rng.randrange(len(real))
    return rng.randrange(len(real))


class Mixed:
    """Infinite stream of (image, text): real crops with probability p_real, synthetic otherwise."""

    def __init__(self, real, synth, p_real, seed, hard=None, hard_len=None, p_hard=0.0):
        self.real, self.synth, self.p, self.rng = real, synth, p_real, random.Random(seed)
        self.hard, self.hard_len, self.p_hard = hard, hard_len, p_hard

    def __iter__(self):
        while True:
            if self.real and self.rng.random() < self.p:
                a, t, _ = self.real[_hard_index(self.real, self.rng, self.hard, self.hard_len, self.p_hard)]
                yield augment(a, self.rng), t
            else:
                a, t = self.synth.sample()
                yield (augment(a, self.rng) if self.rng.random() < 0.7 else a), t


def collate(batch):
    import torch
    wmax = max(a.shape[1] for a, _ in batch)
    wmax = (wmax + 3) // 4 * 4
    x = np.zeros((len(batch), 1, H, wmax), np.float32)
    tg, tl = [], []
    for i, (a, t) in enumerate(batch):
        a = norm(a)
        x[i, 0, :, : a.shape[1]] = a
        if a.shape[1] < wmax:
            x[i, 0, :, a.shape[1]:] = a[:, -1:]
        e = encode(t)
        tg += e
        tl.append(len(e))
    return torch.from_numpy(x), torch.tensor(tg, dtype=torch.long), torch.tensor(tl, dtype=torch.long)


import torch as _torch  # noqa: E402


class _IT(_torch.utils.data.IterableDataset):
    def __init__(s, real, vocab, labels, p_real, sb, hard=None, hard_len=None, p_hard=0.0):
        s.real, s.vocab, s.labels, s.p, s.sb = real, vocab, labels, p_real, sb
        s.hard, s.hard_len, s.p_hard = hard, hard_len, p_hard

    def __iter__(s):
        from synth import Synth
        info = _torch.utils.data.get_worker_info()
        seed = s.sb + (info.id if info else 0)
        return iter(Mixed(s.real, Synth(s.vocab, s.labels, seed), s.p, seed, s.hard, s.hard_len, s.p_hard))


def _worker_init(_wid: int):
    _torch.set_num_threads(1)


def loader(real, vocab, labels, p_real, bs, workers, seed_base, pin_memory=False, hard=None, hard_len=None, p_hard=0.0):
    import torch
    ds = _IT(real, vocab, labels, p_real, seed_base, hard, hard_len, p_hard)
    kw = dict(batch_size=bs, num_workers=workers, collate_fn=collate, pin_memory=pin_memory)
    if workers:
        kw.update(prefetch_factor=4, persistent_workers=True, worker_init_fn=_worker_init)
        if sys.platform == "linux":
            kw["multiprocessing_context"] = "fork"
    return torch.utils.data.DataLoader(ds, **kw)  # pinned batches make the non_blocking copy truly async


def decode(logits, bs):
    out = []
    idx = logits.argmax(-1).cpu().numpy()
    for r in idx:
        s, prev = [], 0
        for i in r:
            if i != prev and i != 0:
                s.append(CHARSET[i - 1])
            prev = i
        out.append("".join(s).strip())
    return out


def evaluate(model, rows, dev, bs=128):
    import torch
    model.eval()
    e = n = w = 0
    order = sorted(range(len(rows)), key=lambda i: rows[i][0].shape[1])
    cuda = str(dev).startswith("cuda")
    with torch.no_grad():
        for s in range(0, len(order), bs):
            ch = [rows[i] for i in order[s:s + bs]]
            x, _, _ = collate([(a, t) for a, t, *_ in ch])
            x = x.to(dev)
            if cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg = model(x)
            else:
                lg = model(x)
            for p, (_, t, *_) in zip(decode(lg.float(), bs), ch):
                e += edit(p.lower(), t.lower()); n += len(t); w += p.lower() == t.lower()
    model.train()
    return {"cer_ci": round(e / max(1, n), 4), "word_acc_ci": round(w / max(1, len(rows)), 4)}


def mine_hard(model, real, dev, rng: random.Random, n: int = 24000, bs: int = 256) -> list[int]:
    """TRAIN-only near-miss hard indices: misread crops excluding gross label noise. Never looks at held-out val."""
    import torch
    if not real:
        return []
    if n >= len(real):
        idx = list(range(len(real)))
    else:
        idx = rng.sample(range(len(real)), n)
    idx.sort(key=lambda i: real[i][0].shape[1])
    hard = []
    cuda = str(dev).startswith("cuda")
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            sub = idx[s:s + bs]
            ch = [real[i] for i in sub]
            x, _, _ = collate([(a, t) for a, t, *_ in ch])
            x = x.to(dev)
            if cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg = model(x)
            else:
                lg = model(x)
            for i, p, (_, t, *_) in zip(sub, decode(lg.float(), bs), ch):
                pl, tl = p.lower(), t.lower()
                if pl != tl and edit(pl, tl) <= max(2, len(tl) // 3):
                    hard.append(i)
    model.train()
    return hard


class EMA:
    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def load_dir(d):
    rows = []
    for f in sorted(glob.glob(d + "/*.pkl")):
        rows += pickle.load(open(f, "rb"))
    return rows


def cmd_train(a):
    import torch
    from model import CRNN
    from synth import Synth, extra_words
    dev = a.device
    real = load_dir(a.real)
    val = load_dir(a.val)
    labels = sorted({t for _, t, _ in real if 1 <= len(t) <= 40})
    docs = glob.glob(os.path.join(os.path.dirname(__file__), "../../../docs/**/*.md"), recursive=True)
    vocab = [w for w in extra_words(docs) if w.lower() != w or len(w) > 2] + [w for l in labels for w in l.split() if w.isalpha() and 2 <= len(w) <= 14]
    # held-out synthetic val (different seed; same fonts, fresh random text)
    sv = Synth(vocab, labels, 987654)
    synval = [(*sv.sample(), "") for _ in range(2000)]
    print(json.dumps({"real": len(real), "val": len(val), "labels": len(labels), "vocab": len(vocab)}), flush=True)
    cuda = str(dev).startswith("cuda")
    max_hard = max(1, min(len(real), 65536))
    hard_buf = torch.zeros(max_hard, dtype=torch.int32).share_memory_()
    hard_len = torch.zeros(1, dtype=torch.int32).share_memory_()
    # Fork DataLoader workers BEFORE initialising CUDA so copy-on-write shares `real` safely without pickling 200k arrays.
    dl = loader(real, vocab, labels, a.p_real, a.bs, a.workers, 1000, pin_memory=cuda,
                hard=hard_buf, hard_len=hard_len, p_hard=a.p_hard)
    it = iter(dl)
    model = CRNN().to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev)
        model.load_state_dict(ck["model"])
        print(json.dumps({"init_from": a.init, "prev_step": ck.get("step"), "prev_eval": ck.get("eval")}), flush=True)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2, **fused_adamw_kwargs(model.parameters()))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    ema = EMA(model, a.ema) if a.ema > 0 else None
    rng_hard = random.Random(2026)

    def update_hard(n_scan: int) -> int:
        if not real or a.p_hard <= 0:
            hard_len[0] = 0
            return 0
        hs = mine_hard(model, real, dev, rng_hard, n=n_scan)
        m = min(len(hs), max_hard)
        if m:
            hard_buf[:m] = torch.tensor(hs[:m], dtype=torch.int32)
        hard_len[0] = m
        return m

    if a.init and a.p_hard > 0:
        print(json.dumps({"hard_init": update_hard(min(len(real), 40000))}), flush=True)
    t0 = time.time()
    total = a.minutes * 60
    best_key, step = (9.0, 0.0), 0
    os.makedirs(a.out, exist_ok=True)

    def _better(r) -> bool:
        return (r["cer_ci"], -r["word_acc_ci"]) < best_key

    def snapshot_eval(step, el, loss):
        nonlocal best_key
        backup = None
        if ema:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
        r, s = evaluate(model, val, dev), evaluate(model, synval, dev)
        nh = update_hard(min(len(real), 24000))
        print(json.dumps({"step": step, "min": round(el / 60, 1), "loss": round(float(loss.detach()), 3),
                          "val_real": r, "val_synth": s, "hard": nh, "ema": bool(ema)}), flush=True)
        if _better(r):
            best_key = (r["cer_ci"], -r["word_acc_ci"])
            torch.save({"model": model.state_dict(), "step": step, "eval": r, "ema": bool(ema)}, os.path.join(a.out, "best.pt"))
        if backup is not None:
            model.load_state_dict(backup)
        return r

    while True:
        el = time.time() - t0
        if el > total:
            break
        x, tg, tl = next(it)
        lr = a.lr * min(1, step / 300) * (0.5 * (1 + np.cos(np.pi * min(1, el / total))) * 0.97 + 0.03)
        for g in opt.param_groups:
            g["lr"] = lr
        x = x.to(dev, non_blocking=True)
        if cuda and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        if cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x)
        lp = logits.float().log_softmax(-1).permute(1, 0, 2)
        il = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, tg, il, tl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ema:
            ema.update(model)
        step += 1
        if step % a.eval_every == 0:
            snapshot_eval(step, time.time() - t0, loss)
    r_raw = evaluate(model, val, dev)
    if ema:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema.copy_to(model)
        r_ema, s = evaluate(model, val, dev), evaluate(model, synval, dev)
        use_ema = (r_ema["cer_ci"], -r_ema["word_acc_ci"]) <= (r_raw["cer_ci"], -r_raw["word_acc_ci"])
        if not use_ema:
            model.load_state_dict(backup)
        r = r_ema if use_ema else r_raw
        print(json.dumps({"final": step, "val_real": r, "val_raw": r_raw, "val_ema": r_ema, "val_synth": s, "ema": use_ema}), flush=True)
    else:
        r, s = r_raw, evaluate(model, synval, dev)
        use_ema = False
        print(json.dumps({"final": step, "val_real": r, "val_synth": s, "ema": False}), flush=True)
    if _better(r):
        torch.save({"model": model.state_dict(), "step": step, "eval": r, "ema": use_ema}, os.path.join(a.out, "best.pt"))


def cmd_export(a):
    import torch
    from model import CRNN
    ck = torch.load(a.ckpt, map_location="cpu")
    m = CRNN()
    m.load_state_dict(ck["model"])
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 1, H, 96), a.out, input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "b", 3: "w"}, "logits": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    meta = {"charset": CHARSET, "height": H, "mean": MEAN, "std": STD, "max_width": 320, "stride": 4,
            "eval": ck.get("eval"), "step": ck.get("step"), "params": sum(p.numel() for p in m.parameters())}
    open(os.path.splitext(a.out)[0] + ".json", "w").write(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps({"exported": a.out, "bytes": os.path.getsize(a.out)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--real", required=True); t.add_argument("--val", required=True); t.add_argument("--out", required=True)
    t.add_argument("--minutes", type=float, default=25); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-3); t.add_argument("--p-real", type=float, default=0.55)
    t.add_argument("--device", default="cuda"); t.add_argument("--workers", type=int, default=16); t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--init", default="", help="optional checkpoint (best.pt) to continue fine-tuning from")
    t.add_argument("--ema", type=float, default=0.999, help="EMA decay; 0 disables")
    t.add_argument("--p-hard", type=float, default=0.25, help="probability of sampling a TRAIN hard crop")
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"train": cmd_train, "export": cmd_export}[a.cmd](a)
