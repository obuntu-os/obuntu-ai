#!/usr/bin/env python3
"""Obuntu Screen detector: our own from-scratch UI element detector (no pretrained weights).

Finds every button, field, toggle, list/menu item, tab, link, icon, text label and image on a
screenshot, so the computer-use model can read a short element list instead of thousands of image
tokens. CenterNet-style: a small depthwise-conv backbone with a top-down neck to stride 4, then a
class heatmap, box size (log w/h) and sub-pixel offset per location.

    detect.py train --data boxes-a.jsonl --data boxes-b.jsonl --out DIR [--steps 20000]
    detect.py eval  --ckpt DIR/best.pt --data boxes.jsonl
    detect.py export --ckpt DIR/best.pt --out obuntu-screen-det.onnx

CPU-fast variant (docs/models/cpu-speed.md): --act relu --head shared, warm-started and distilled from the
dense-head model:
    detect.py train ... --act relu --head shared --distill OLD/best.pt
The architecture is stored in the checkpoint, so eval and export need no flags.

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
ACTS = {"gelu": nn.GELU, "relu": nn.ReLU}
# relu: ONNX Runtime fuses it into its blocked-layout (NCHWc) convolutions. It has no GELU in that layout, so every
# GELU costs the function itself plus a reorder out of the layout and back.


class Block(nn.Module):
    """Depthwise 7x7 -> norm -> pointwise expand/contract (ConvNeXt-style, BN for speed on CPU)."""

    def __init__(self, c: int, act: str = "gelu"):
        super().__init__()
        self.act = ACTS[act]()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * 3, 1)
        self.pw2 = nn.Conv2d(c * 3, c, 1)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.bn(self.dw(x)))))


class Down(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x):
        return self.bn(self.conv(x))


class ScreenDet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), depths=(2, 2, 4, 2), neck: int = 96,
                 act: str = "gelu", head: str = "dense"):
        super().__init__()
        self.arch = {"widths": list(widths), "depths": list(depths), "neck": neck, "act": act, "head": head}
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 4, stride=4, bias=False), nn.BatchNorm2d(widths[0]))  # /4
        stages, downs = [], []
        for i, (w, d) in enumerate(zip(widths, depths)):
            if i:
                downs.append(Down(widths[i - 1], w))
            stages.append(nn.Sequential(*[Block(w, act) for _ in range(d)]))
        self.stages, self.downs = nn.ModuleList(stages), nn.ModuleList(downs)
        self.lat = nn.ModuleList([nn.Conv2d(w, neck, 1) for w in widths])
        self.smooth = nn.Sequential(nn.Conv2d(neck, neck, 3, padding=1, groups=neck, bias=False),
                                    nn.BatchNorm2d(neck), nn.Conv2d(neck, neck, 1), ACTS[act]())
        self.shared = head in ("shared", "shared2")
        if self.shared:                    # one depthwise-separable trunk, one 1x1 for all three outputs
            self.trunk = nn.Sequential(nn.Conv2d(neck, neck, 5, padding=2, groups=neck, bias=False),
                                       nn.BatchNorm2d(neck), nn.Conv2d(neck, neck, 1), ACTS[act]())
            self.extra = None
            if head == "shared2":          # one more, residual; its last layer starts at 0, so it starts as "shared"
                self.extra = nn.Sequential(nn.Conv2d(neck, neck, 7, padding=3, groups=neck, bias=False),
                                           nn.BatchNorm2d(neck), ACTS[act](), nn.Conv2d(neck, neck, 1))
                nn.init.zeros_(self.extra[-1].weight)
                nn.init.zeros_(self.extra[-1].bias)
            self.out = nn.Conv2d(neck, NC + 4, 1)
            nn.init.constant_(self.out.bias, 0.0)
            nn.init.constant_(self.out.bias[:NC], -4.6)      # prior 0.01
            return
        if head != "dense":
            raise ValueError(f"unknown head {head!r}")

        def dense(co, bias=0.0):
            h = nn.Sequential(nn.Conv2d(neck, neck, 3, padding=1), ACTS[act](), nn.Conv2d(neck, co, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm = dense(NC, bias=-4.6)      # prior 0.01
        self.wh = dense(2)
        self.off = dense(2)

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
        if self.shared:
            y = self.trunk(y)
            if self.extra is not None:
                y = y + self.extra(y)
            return torch.split(self.out(y), [NC, 2, 2], dim=1)
        return self.hm(y), self.wh(y), self.off(y)


def from_ckpt(ck: dict) -> ScreenDet:
    """The model a checkpoint holds; checkpoints from before --act/--head are the dense GELU model."""
    m = ScreenDet(**ck.get("arch", {}))
    m.load_state_dict(ck["model"])
    return m


def warm_start(model: nn.Module, state: dict) -> int:
    """Copy every tensor whose name and shape match; returns how many. The rest keeps its fresh init."""
    own = model.state_dict()
    hit = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict({**own, **hit})
    return len(hit)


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
    def __init__(self, rows: list[dict], size: int = 1024, train: bool = True, max_obj: int = 512, raw: bool = False):
        """raw: return the uint8 picture; the trainer then does the colours and scaling on the GPU (to_input)."""
        self.raw = raw
        self.rows, self.size, self.train, self.max_obj = rows, size, train, max_obj

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        """i: a row number, or (row number, zoom) from TightBatches."""
        from PIL import Image, ImageOps
        i, zoom = i if isinstance(i, tuple) else (i, None)
        r = self.rows[i]
        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        scale = self.size / max(w, h)
        if self.train:
            scale *= zoom or random.uniform(0.7, 1.15)
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        img = img.resize((nw, nh), Image.BILINEAR)
        S = self.size
        canvas = Image.new("RGB", (S, S), (0, 0, 0))
        ox = oy = 0
        if self.train and (nw > S or nh > S):          # random crop when zoomed in
            ox, oy = random.randint(0, max(0, nw - S)), random.randint(0, max(0, nh - S))
        canvas.paste(img.crop((ox, oy, ox + min(S, nw), oy + min(S, nh))), (0, 0))
        if self.train and not self.raw:
            if random.random() < 0.3:
                canvas = ImageOps.invert(canvas)        # light <-> dark themes
            if random.random() < 0.5:
                arr = np.asarray(canvas, dtype=np.float32)
                arr = arr[..., np.random.permutation(3)] * random.uniform(0.75, 1.2) + random.uniform(-25, 25)
                canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if self.raw:
            x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).contiguous()
        else:
            x = (torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1) - 0.5) / 0.25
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
        out = (x, torch.from_numpy(hm), torch.from_numpy(ind), torch.from_numpy(wh), torch.from_numpy(off), torch.from_numpy(mask))
        return (*out, torch.tensor([min(S, nh), min(S, nw)])) if self.raw else out


class TightBatches(torch.utils.data.Sampler):
    """Batches of similarly shaped screens at one shared zoom, so tight() can cut the padding off.

    The desktop pads a screen only to a multiple of 32. A model trained on black-padded squares learns to use the black
    border and is worse without it (measured: -1.2 F1 points on the same screens)."""

    def __init__(self, rows: list[dict], batch: int):
        self.shape, self.batch = [r["height"] / r["width"] for r in rows], batch

    def __len__(self):
        return len(self.shape) // self.batch

    def __iter__(self):
        order = sorted(range(len(self.shape)), key=lambda i: (round(self.shape[i], 2), random.random()))
        b = [order[k:k + self.batch] for k in range(0, len(order) - self.batch + 1, self.batch)]
        random.shuffle(b)
        for ix in b:
            z = random.uniform(0.7, 1.15)
            yield [(i, z) for i in ix]


def tight(x, hm, ind, ext):
    """Cut a batch to its largest picture, rounded up to 32 as on the desktop; `ind` is renumbered for the new width."""
    h, w = (int(v + 31) // 32 * 32 for v in ext.amax(0).tolist())
    O, W = hm.shape[-1], w // STRIDE
    ind = torch.div(ind, O, rounding_mode="floor") * W + ind % O
    return x[..., :h, :w], hm[..., :h // STRIDE, :W], ind.clamp(max=h // STRIDE * W - 1)


def to_input(x: torch.Tensor) -> torch.Tensor:
    """uint8 pictures (B,3,H,W) on the training device -> normalised input, with ScreenData's colour changes per picture:
    30% inverted (light <-> dark themes), 50% channel shuffle + contrast + brightness."""
    x = x.float()
    B = len(x)
    pick = lambda p: (torch.rand(B, 1, 1, 1, device=x.device) < p)  # noqa: E731
    x = torch.where(pick(0.3), 255 - x, x)
    perm = torch.rand(B, 3, device=x.device).argsort(1)
    y = x.gather(1, perm[:, :, None, None].expand_as(x))
    y = y * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.2) + torch.empty(B, 1, 1, 1, device=x.device).uniform_(-25, 25)
    x = torch.where(pick(0.5), y.clamp(0, 255), x)
    return (x / 255 - 0.5) / 0.25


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


def distill_loss(out, teacher):
    """Follow the teacher everywhere, weighted by how sure it is that something is there: soft-label focal BCE on the
    heatmap (0 when equal), L1 on size and offset."""
    phm, pwh, poff = (o.float() for o in out)
    thm, twh, toff = (o.float() for o in teacher)
    q = thm.sigmoid()
    n = (q > 0.3).sum().clamp(min=1)
    l_hm = (F.binary_cross_entropy_with_logits(phm, q, reduction="none")
            - F.binary_cross_entropy_with_logits(thm, q, reduction="none"))
    l_hm = (l_hm * (phm.sigmoid() - q).abs()).sum() / n
    w = q.amax(1, keepdim=True)
    w = w * (w > 0.1)
    nb = w.sum().clamp(min=1)
    l_box = ((pwh - twh).abs() * w).sum() / nb * 0.5 + ((poff - toff).abs() * w).sum() / nb
    return l_hm + l_box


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
    amp = amp_dtype(device) if device.type == "cuda" else torch.bfloat16
    ds = ScreenData(rows[:limit], size=size, train=False)
    tp = fp = fn = cls_ok = 0
    t0 = time.time()
    for i in range(len(ds)):
        x = ds[i][0]
        k = size / max(ds.rows[i]["width"], ds.rows[i]["height"])          # the desktop's padding: to a multiple of 32
        x = x[:, :(int(ds.rows[i]["height"] * k) + 31) // 32 * 32, :(int(ds.rows[i]["width"] * k) + 31) // 32 * 32]
        with torch.autocast("cuda", dtype=amp, enabled=device.type == "cuda"):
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
def amp_dtype(device) -> torch.dtype:
    """bf16 needs Ampere or newer; a T4/P100 only emulates it, so those get fp16 (with loss scaling in training)."""
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def lr_at(done: float, peak: float, warm: float = 0.05) -> float:
    """One cycle over the run: linear warm-up from peak/25, then cosine down to ~0."""
    if done < warm:
        return peak * (0.04 + 0.96 * done / warm)
    return max(peak * 1e-4, peak * 0.5 * (1 + math.cos(math.pi * min(1.0, (done - warm) / (1 - warm)))))


def train(a):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.manual_seed(0)
    random.seed(0)
    device = torch.device("cuda")
    rows = load_rows(a.data)
    tr, va = (rows, load_rows([a.val])) if a.val else split(rows)
    print(json.dumps({"train_screens": len(tr), "val_screens": len(va)}), flush=True)
    model = ScreenDet(neck=a.neck, act=a.act, head=a.head)
    teacher = None
    if a.distill:
        teacher = from_ckpt(torch.load(a.distill, map_location="cpu", weights_only=False))
        teacher = teacher.eval().requires_grad_(False).to(device).to(memory_format=torch.channels_last)
    if a.init or a.distill:
        src = a.init or a.distill
        ck0 = torch.load(src, map_location="cpu", weights_only=False)
        n = warm_start(model, ck0["model"])
        print(json.dumps({"init_from": src, "tensors": n, "of": len(model.state_dict()), "prev_step": ck0.get("step"),
                          "prev_eval": ck0.get("eval")}), flush=True)
    model = model.to(device).to(memory_format=torch.channels_last)
    print(json.dumps({"params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}), flush=True)
    dl = torch.utils.data.DataLoader(ScreenData(tr, size=a.size, raw=True), batch_sampler=TightBatches(tr, a.batch),
                                     num_workers=a.workers, persistent_workers=a.workers > 0,
                                     pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05,
                            **fused_adamw_kwargs(model.parameters()))
    amp = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    step, best = 0, -1.0
    t0 = time.time()
    done = 0.0                                             # share of the run finished: by steps, or by the time budget
    while done < 1:
        for x, hm, ind, wh, off, mask, ext in dl:
            x, hm, ind = tight(x, hm, ind, ext)
            x = to_input(x.to(device, non_blocking=True)).to(memory_format=torch.channels_last)
            hm, ind, wh, off, mask = (t.to(device, non_blocking=True) for t in (hm, ind, wh, off, mask))
            with torch.autocast("cuda", dtype=amp):
                o = model(x)
            loss, parts = loss_fn(o, hm, ind, wh, off, mask)
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=amp):
                    to = teacher(x)
                loss = loss + a.distill_weight * distill_loss(o, to)
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(done, a.lr)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            done = max(step / a.steps, (time.time() - t0) / 60 / a.minutes if a.minutes else 0.0)
            if step % 100 == 0:
                print(json.dumps({"step": step, "loss": round(loss.item(), 4), "hm": round(parts[0].item(), 4),
                                  "wh": round(parts[1].item(), 4), "off": round(parts[2].item(), 4),
                                  "min": round((time.time() - t0) / 60, 1),
                                  "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
            if step % a.eval_every == 0 or done >= 1:
                ev = evaluate(model, va, a.size, device)
                ev["step"] = step
                print(json.dumps({"eval": ev}), flush=True)
                ck = {"model": model.state_dict(), "arch": model.arch, "size": a.size, "classes": CLASSES, "eval": ev, "step": step}
                torch.save(ck, out / "last.pt")
                if ev["f1"] > best:
                    best = ev["f1"]
                    torch.save(ck, out / "best.pt")
            if done >= 1:
                break
    print(json.dumps({"done": True, "best_f1": best}), flush=True)


def cmd_eval(a):
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = from_ckpt(ck)
    model.to(device)
    rows = [json.loads(l) for p in a.data for l in open(p)]
    print(json.dumps({"thresh": a.thresh, "nms_iou": a.nms_iou,
                      **evaluate(model, rows, ck["size"], device, limit=a.limit, thresh=a.thresh, nms_iou=a.nms_iou)}))


def export(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = from_ckpt(ck)
    model.eval()
    S = ck["size"]
    torch.onnx.export(model, torch.zeros(1, 3, S, S), a.out, input_names=["image"],
                      output_names=["heatmap", "size", "offset"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {2: "h", 3: "w"}, "heatmap": {2: "h4", 3: "w4"},
                                    "size": {2: "h4", 3: "w4"}, "offset": {2: "h4", 3: "w4"}})
    meta = {"classes": CLASSES, "stride": STRIDE, "size": S, "mean": 0.5, "std": 0.25, "thresh": a.thresh,
            "threads": 4 if model.arch["head"].startswith("shared") else 8,      # fastest measured (docs/models/cpu-speed.md)
            "eval": ck.get("eval")}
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
    t.add_argument("--val", default="", help="rows to pick the checkpoint on; default: the 4%% hash split of --data")
    t.add_argument("--minutes", type=float, default=0, help="time budget: the schedule ends at --steps or here, whichever is first")
    t.add_argument("--act", choices=sorted(ACTS), default="gelu")
    t.add_argument("--head", choices=("dense", "shared", "shared2"), default="dense")
    t.add_argument("--neck", type=int, default=96)
    t.add_argument("--distill", default="", help="teacher checkpoint; also the warm start unless --init is given")
    t.add_argument("--distill-weight", type=float, default=1.0)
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
