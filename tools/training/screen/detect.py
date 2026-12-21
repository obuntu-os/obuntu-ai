#!/usr/bin/env python3
"""Obuntu Screen detector: our own from-scratch UI element detector (no pretrained weights).

Finds every button, field, toggle, list/menu item, tab, link, icon, text label and image on a
screenshot, so the computer-use model can read a short element list instead of thousands of image
tokens. CenterNet-style: a small depthwise-conv backbone with a top-down neck to stride 4, then a
class heatmap, box size (log w/h) and sub-pixel offset per location.

    detect.py train --data boxes-a.jsonl --data boxes-b.jsonl --out DIR [--steps 20000]
    detect.py eval  --ckpt DIR/best.pt --data boxes.jsonl
    detect.py export --ckpt DIR/best.pt --out obuntu-screen-det.onnx

Training data comes from tools/datasets/screen_boxes.py (EVAL_ONLY folders are refused there and here).
NVIDIA GPU only for training (CUDA_VISIBLE_DEVICES=0); export is CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "datasets"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import decontam  # noqa: E402
from gpu_meter import fused_adamw_kwargs  # noqa: E402
from screen_boxes import CLASSES  # noqa: E402

STRIDE = 4
NC = len(CLASSES)


# ---------------------------------------------------------------- model
class Block(nn.Module):
    """Depthwise 7x7 -> norm -> pointwise expand/contract (ConvNeXt-style, BN for speed on CPU)."""

    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * 3, 1)
        self.pw2 = nn.Conv2d(c * 3, c, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.bn(self.dw(x)))))


class Down(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x):
        return self.bn(self.conv(x))


class ScreenDet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), depths=(2, 2, 4, 2), neck: int = 96):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 4, stride=4, bias=False), nn.BatchNorm2d(widths[0]))  # /4
        stages, downs = [], []
        for i, (w, d) in enumerate(zip(widths, depths)):
            if i:
                downs.append(Down(widths[i - 1], w))
            stages.append(nn.Sequential(*[Block(w) for _ in range(d)]))
        self.stages, self.downs = nn.ModuleList(stages), nn.ModuleList(downs)
        self.lat = nn.ModuleList([nn.Conv2d(w, neck, 1) for w in widths])
        self.smooth = nn.Sequential(nn.Conv2d(neck, neck, 3, padding=1, groups=neck, bias=False),
                                    nn.BatchNorm2d(neck), nn.Conv2d(neck, neck, 1), nn.GELU())

        def head(co, bias=0.0):
            h = nn.Sequential(nn.Conv2d(neck, neck, 3, padding=1), nn.GELU(), nn.Conv2d(neck, co, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm = head(NC, bias=-4.6)      # prior 0.01
        self.wh = head(2)
        self.off = head(2)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for i, st in enumerate(self.stages):
            if i:
                x = self.downs[i - 1](x)
            x = st(x)
            feats.append(x)
        y = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):          # top-down to stride 4
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="nearest") + self.lat[i](feats[i])
        y = self.smooth(y)
        return self.hm(y), self.wh(y), self.off(y)


# ---------------------------------------------------------------- data
def load_rows(paths: list[str]) -> list[dict]:
    decontam.guard_paths(paths)
    rows = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("boxes"):
                decontam.guard_paths([r["image"]])
                rows.append(r)
    return rows


def split(rows: list[dict], val_frac: float = 0.04):
    """Deterministic by image path hash, so the same screenshot is never in both."""
    tr, va = [], []
    for r in rows:
        h = int(hashlib.sha1(r["image"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (va if h < val_frac else tr).append(r)
    return tr, va


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    a1, b1 = 1, (h + w)
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2 = 4, 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return max(0.0, min(r1, r2, r3))


def draw_gaussian(hm: np.ndarray, cx: int, cy: int, r: int) -> None:
    d = 2 * r + 1
    sigma = d / 6
    ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    H, W = hm.shape
    l, ri = min(cx, r), min(W - cx, r + 1)
    t, b = min(cy, r), min(H - cy, r + 1)
    if ri <= 0 or b <= 0 or l < 0 or t < 0:
        return
    np.maximum(hm[cy - t:cy + b, cx - l:cx + ri], g[r - t:r + b, r - l:r + ri], out=hm[cy - t:cy + b, cx - l:cx + ri])


class ScreenData(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], size: int = 1024, train: bool = True, max_obj: int = 512):
        self.rows, self.size, self.train, self.max_obj = rows, size, train, max_obj

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image, ImageOps
        r = self.rows[i]
        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        scale = self.size / max(w, h)
        if self.train:
            scale *= random.uniform(0.7, 1.15)
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        img = img.resize((nw, nh), Image.BILINEAR)
        S = self.size
        canvas = Image.new("RGB", (S, S), (0, 0, 0))
        ox = oy = 0
        if self.train and (nw > S or nh > S):          # random crop when zoomed in
            ox, oy = random.randint(0, max(0, nw - S)), random.randint(0, max(0, nh - S))
        canvas.paste(img.crop((ox, oy, ox + min(S, nw), oy + min(S, nh))), (0, 0))
        if self.train:
            if random.random() < 0.3:
                canvas = ImageOps.invert(canvas)        # light <-> dark themes
            if random.random() < 0.5:
                arr = np.asarray(canvas, dtype=np.float32)
                arr = arr[..., np.random.permutation(3)] * random.uniform(0.75, 1.2) + random.uniform(-25, 25)
                canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - 0.5) / 0.25
        O = S // STRIDE
        hm = np.zeros((NC, O, O), np.float32)
        ind = np.zeros(self.max_obj, np.int64)
        wh = np.zeros((self.max_obj, 2), np.float32)
        off = np.zeros((self.max_obj, 2), np.float32)
        mask = np.zeros(self.max_obj, np.float32)
        k = 0
        for x0, y0, x1, y1, c, _t in r["boxes"]:
            x0, x1 = x0 * scale - ox, x1 * scale - ox
            y0, y1 = y0 * scale - oy, y1 * scale - oy
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(S - 1, x1), min(S - 1, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw < 2 or bh < 2 or k >= self.max_obj:
                continue
            cx, cy = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE
            ix, iy = min(O - 1, int(cx)), min(O - 1, int(cy))
            rad = max(0, int(gaussian_radius(bh / STRIDE, bw / STRIDE)))
            draw_gaussian(hm[int(c)], ix, iy, rad)
            ind[k] = iy * O + ix
            wh[k] = (math.log(bw / STRIDE), math.log(bh / STRIDE))
            off[k] = (cx - ix, cy - iy)
            mask[k] = 1
            k += 1
        return x, torch.from_numpy(hm), torch.from_numpy(ind), torch.from_numpy(wh), torch.from_numpy(off), torch.from_numpy(mask)


# ---------------------------------------------------------------- loss / decode
def focal(pred_logits, gt):
    p = pred_logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pos_l.sum() + neg_l.sum()) / n


def gather(feat, ind):
    B, C, H, W = feat.shape
    f = feat.reshape(B, C, H * W).permute(0, 2, 1)
    return f.gather(1, ind.unsqueeze(-1).expand(-1, -1, C))


def loss_fn(out, hm, ind, wh, off, mask):
    phm, pwh, poff = out
    l_hm = focal(phm.float(), hm)
    m = mask.unsqueeze(-1)
    n = m.sum().clamp(min=1)
    l_wh = (F.l1_loss(gather(pwh.float(), ind), wh, reduction="none") * m).sum() / n
    l_off = (F.l1_loss(gather(poff.float(), ind), off, reduction="none") * m).sum() / n
    # detached 0-d tensors: the caller reads them with .item() only at log steps (no per-step sync)
    return l_hm + 0.5 * l_wh + l_off, (l_hm.detach(), l_wh.detach(), l_off.detach())


def nms_boxes(boxes: torch.Tensor, scores: torch.Tensor, iou_max: float = 0.6) -> torch.Tensor:
    """Class-agnostic greedy NMS matching runtime screen_det.py."""
    if len(boxes) <= 1 or iou_max <= 0:
        return torch.arange(len(boxes), device=boxes.device)
    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    m = iou(boxes, boxes)
    for idx in order.tolist():
        if all(float(m[idx, k]) <= iou_max for k in keep):
            keep.append(idx)
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def decode(out, k: int = 300, thresh: float = 0.25, nms_iou: float = 0.6):
    phm, pwh, poff = out
    heat = phm.sigmoid()
    keep = (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).float()
    heat = heat * keep
    B, C, H, W = heat.shape
    scores, idx = heat.reshape(B, -1).topk(k)
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    res = []
    for b in range(B):
        s = scores[b]
        sel = s > thresh
        p = pix[b][sel]
        whb = pwh[b].reshape(2, -1)[:, p].exp() * STRIDE
        ofb = poff[b].reshape(2, -1)[:, p]
        cx = (xs[b][sel] + ofb[0]) * STRIDE
        cy = (ys[b][sel] + ofb[1]) * STRIDE
        boxes = torch.stack([cx - whb[0] / 2, cy - whb[1] / 2, cx + whb[0] / 2, cy + whb[1] / 2], -1)
        sc_b = s[sel]
        cl_b = cls[b][sel]
        if nms_iou > 0 and len(boxes) > 1:
            ki = nms_boxes(boxes, sc_b, nms_iou)
            boxes, cl_b, sc_b = boxes[ki], cl_b[ki], sc_b[ki]
        res.append((boxes, cl_b, sc_b))
    return res


def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1)
    ab = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-6)


@torch.no_grad()
def evaluate(model, rows, size, device, limit: int = 400, thresh: float = 0.34, nms_iou: float = 0.6):
    """Element recall/precision at IoU 0.5 (class-agnostic, after runtime NMS) + class accuracy on matched boxes."""
    model.eval()
    ds = ScreenData(rows[:limit], size=size, train=False)
    tp = fp = fn = cls_ok = 0
    t0 = time.time()
    for i in range(len(ds)):
        x, hm, ind, wh, off, mask = ds[i]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x.unsqueeze(0).to(device))
        boxes, cls, _ = decode([o.float() for o in out], thresh=thresh, nms_iou=nms_iou)[0]
        r = ds.rows[i]
        sc = size / max(r["width"], r["height"])
        gt = torch.tensor([[b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc] for b in r["boxes"]], device=device)
        gc = torch.tensor([b[4] for b in r["boxes"]], device=device)
        if len(boxes) == 0:
            fn += len(gt)
            continue
        m = iou(boxes, gt)
        best, bj = m.max(1)
        used = set()
        for bi in torch.argsort(best, descending=True).tolist():
            j = int(bj[bi])
            if best[bi] >= 0.5 and j not in used:
                used.add(j)
                tp += 1
                cls_ok += int(cls[bi] == gc[j])
            else:
                fp += 1
        fn += len(gt) - len(used)
    model.train()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"recall": round(rec, 4), "precision": round(prec, 4), "f1": round(2 * rec * prec / max(1e-9, rec + prec), 4),
            "class_acc": round(cls_ok / max(1, tp), 4), "ms_per_screen": round(1000 * (time.time() - t0) / max(1, len(ds)), 1),
            "screens": len(ds)}


# ---------------------------------------------------------------- commands
def train(a):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.manual_seed(0)
    random.seed(0)
    device = torch.device("cuda")
    rows = load_rows(a.data)
    tr, va = split(rows)
    print(json.dumps({"train_screens": len(tr), "val_screens": len(va)}), flush=True)
    model = ScreenDet().to(device).to(memory_format=torch.channels_last)
    if a.init:
        ck0 = torch.load(a.init, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        print(json.dumps({"init_from": a.init, "prev_step": ck0.get("step"), "prev_eval": ck0.get("eval")}), flush=True)
    print(json.dumps({"params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}), flush=True)
    dl = torch.utils.data.DataLoader(ScreenData(tr, size=a.size), batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0,
                                     pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05,
                            **fused_adamw_kwargs(model.parameters()))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    step, best = 0, -1.0
    t0 = time.time()
    while step < a.steps:
        for x, hm, ind, wh, off, mask in dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            hm, ind, wh, off, mask = (t.to(device, non_blocking=True) for t in (hm, ind, wh, off, mask))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x)
            loss, parts = loss_fn(o, hm, ind, wh, off, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(json.dumps({"step": step, "loss": round(loss.item(), 4), "hm": round(parts[0].item(), 4),
                                  "wh": round(parts[1].item(), 4), "off": round(parts[2].item(), 4),
                                  "min": round((time.time() - t0) / 60, 1),
                                  "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
            if step % a.eval_every == 0 or step >= a.steps:
                ev = evaluate(model, va, a.size, device)
                ev["step"] = step
                print(json.dumps({"eval": ev}), flush=True)
                ck = {"model": model.state_dict(), "size": a.size, "classes": CLASSES, "eval": ev, "step": step}
                torch.save(ck, out / "last.pt")
                if ev["f1"] > best:
                    best = ev["f1"]
                    torch.save(ck, out / "best.pt")
            if step >= a.steps:
                break
    print(json.dumps({"done": True, "best_f1": best}), flush=True)


def cmd_eval(a):
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = ScreenDet()
    model.load_state_dict(ck["model"])
    model.to(device)
    rows = [json.loads(l) for p in a.data for l in open(p)]
    print(json.dumps({"thresh": a.thresh, "nms_iou": a.nms_iou,
                      **evaluate(model, rows, ck["size"], device, limit=a.limit, thresh=a.thresh, nms_iou=a.nms_iou)}))


def export(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = ScreenDet()
    model.load_state_dict(ck["model"])
    model.eval()
    S = ck["size"]
    torch.onnx.export(model, torch.zeros(1, 3, S, S), a.out, input_names=["image"],
                      output_names=["heatmap", "size", "offset"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {2: "h", 3: "w"}, "heatmap": {2: "h4", 3: "w4"},
                                    "size": {2: "h4", 3: "w4"}, "offset": {2: "h4", 3: "w4"}})
    meta = {"classes": CLASSES, "stride": STRIDE, "size": S, "mean": 0.5, "std": 0.25, "thresh": a.thresh, "eval": ck.get("eval")}
    pathlib.Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"onnx": a.out, **meta}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", action="append", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--size", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--workers", type=int, default=3)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--init", default="", help="optional checkpoint (best.pt) to continue fine-tuning from")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--data", action="append", required=True)
    e.add_argument("--limit", type=int, default=400)
    e.add_argument("--cpu", action="store_true")
    e.add_argument("--thresh", type=float, default=0.34)
    e.add_argument("--nms-iou", type=float, default=0.6)
    x = sub.add_parser("export")
    x.add_argument("--ckpt", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--thresh", type=float, default=0.34, help="confidence cut-off chosen on held-out screens")
    a = ap.parse_args(argv)
    {"train": train, "eval": cmd_eval, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
