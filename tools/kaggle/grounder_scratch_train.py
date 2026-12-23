#!/usr/bin/env python3
"""100% From-Scratch MIT Visual UI Grounder (`obuntu-grounder`).

Zero third-party pretrained weights. Trains a compact, high-resolution visual
grounding network from random initialization to predict exact sub-pixel UI click
coordinates and bounding boxes in a single non-autoregressive forward pass
(~30 ms pure CPU / ~3 ms GPU, ~30-45 MB ONNX int8).

Architecture (`ObuntuGrounder`, ~26M params):
  - Multi-scale ConvNeXt-FPN Vision Encoder (stride 4/8/16/32 -> fused H/4xW/4 map)
  - 100% from-scratch Byte/Character Transformer Text Encoder (4-layer d=256)
  - Multi-scale Vision-Language FiLM + Bidirectional Cross-Attention at H/16 & H/8
  - 2D Gaussian Spatial Click-Heatmap Head (Focal Loss) + Sub-Pixel Offset + BBox + Confidence

Permissive training datasets (strictly excluding held-out eval apps & all .EVAL_ONLY benchmarks):
  - ServiceNow/GroundCUA (MIT) — train apps only (6 held-out apps excluded)
  - OS-Atlas Linux desktop subset (Apache-2.0) when available
  - Synthetic multi-scale jittered crops & relative spatial QA pairs generated on-the-fly

Weight averaging: rank 0 keeps an EMA copy of the weights per decay in OBUNTU_GROUNDER_EMA_DECAYS
(default "0.9985,0.9998"; "" turns it off), evaluates raw and every EMA on the unseen-app val set each
epoch, saves each one's best checkpoint, and exports whichever scored best (named in metrics.json).

Exports `obuntu-grounder.onnx`, `obuntu-grounder.int8.onnx`, `config.json`, and `metrics.json`.
"""
from __future__ import annotations

import copy
import datetime
import io
import json
import math
import os
import pathlib
import pickle
import random
import subprocess
import sys
import tarfile
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

# Strictly held-out GroundCUA apps (never included in training)
HELD_OUT_APPS = frozenset({
    "gimp", "blender", "vscode", "code", "visual studio code",
    "libreoffice_calc", "libreoffice calc", "calc",
    "firefox", "mozilla firefox", "thunderbird",
})

IMG_W = int(os.environ.get("OBUNTU_GROUNDER_W", "640"))
IMG_H = int(os.environ.get("OBUNTU_GROUNDER_H", "384"))
STRIDE = 4
MAX_TEXT_LEN = 128


def is_held_out_app(app_name: str) -> bool:
    low = str(app_name or "").strip().lower()
    return any(h in low for h in HELD_OUT_APPS)


def encode_text_bytes(text: str, max_len: int = MAX_TEXT_LEN) -> list[int]:
    """UTF-8 byte tokenizer (0=pad, 1=bos, 2=eos, 3..258=raw byte+3). Zero external vocab files."""
    raw = str(text or "").strip().encode("utf-8", errors="ignore")[: max_len - 2]
    ids = [1] + [b + 3 for b in raw] + [2]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def make_gaussian_heatmap(
    cx_norm: float,
    cy_norm: float,
    hm_w: int,
    hm_h: int,
    sigma: float = 2.5,
) -> tuple[np.ndarray, int, int, float, float]:
    """Generate a 2D Gaussian target heatmap in [0, 1] plus grid cell & sub-pixel offset."""
    gx = float(np.clip(cx_norm * hm_w, 0.0, hm_w - 1e-4))
    gy = float(np.clip(cy_norm * hm_h, 0.0, hm_h - 1e-4))
    ix = int(min(hm_w - 1, max(0, math.floor(gx))))
    iy = int(min(hm_h - 1, max(0, math.floor(gy))))
    dx = gx - ix
    dy = gy - iy
    ys = np.arange(hm_h, dtype=np.float32)[:, None]
    xs = np.arange(hm_w, dtype=np.float32)[None, :]
    hm = np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    return hm, ix, iy, dx, dy


def decode_heatmap_point(
    heatmap_logits: np.ndarray,
    offsets: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Decode normalized (x, y) in [0, 1] and peak confidence from (H, W) logits."""
    hm = 1.0 / (1.0 + np.exp(-np.clip(heatmap_logits, -30.0, 30.0)))
    h, w = hm.shape
    flat_idx = int(np.argmax(hm))
    iy, ix = divmod(flat_idx, w)
    conf = float(hm[iy, ix])
    dx = dy = 0.5
    if offsets is not None and offsets.shape == (2, h, w):
        dx = float(np.clip(offsets[0, iy, ix], 0.0, 1.0))
        dy = float(np.clip(offsets[1, iy, ix], 0.0, 1.0))
    return (ix + dx) / float(w), (iy + dy) / float(h), conf


def build_model(d_text: int = 256, vis_dims: tuple[int, int, int, int] = (64, 128, 256, 384)):
    """Build 100% from-scratch ObuntuGrounder PyTorch nn.Module."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvNeXtBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = nn.GroupNorm(8, dim)
            self.pw1 = nn.Conv2d(dim, dim * 3, kernel_size=1)
            self.pw2 = nn.Conv2d(dim * 3, dim, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw(x)
            h = self.norm(h)
            h = F.gelu(self.pw1(h))
            h = self.pw2(h)
            return x + h

    class CrossAttnFusion(nn.Module):
        def __init__(self, dim: int, n_heads: int = 8):
            super().__init__()
            self.norm_v = nn.LayerNorm(dim)
            self.norm_t = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
            self.norm_ff = nn.LayerNorm(dim)
            self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        def forward(self, vis_map: torch.Tensor, txt_seq: torch.Tensor, txt_pad: torch.Tensor) -> torch.Tensor:
            b, c, h, w = vis_map.shape
            v = vis_map.flatten(2).transpose(1, 2)  # (B, HW, C)
            vn = self.norm_v(v)
            tn = self.norm_t(txt_seq)
            attn_out, _ = self.attn(vn, tn, tn, key_padding_mask=txt_pad, need_weights=False)
            v = v + attn_out
            v = v + self.ff(self.norm_ff(v))
            return v.transpose(1, 2).reshape(b, c, h, w)

    class TextEncoder(nn.Module):
        def __init__(self, vocab: int = 260, dim: int = 256, layers: int = 4, heads: int = 4, max_len: int = MAX_TEXT_LEN):
            super().__init__()
            self.tok = nn.Embedding(vocab, dim, padding_idx=0)
            self.pos = nn.Embedding(max_len, dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 3,
                dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
            )
            self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.norm = nn.LayerNorm(dim)

        def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, t = token_ids.shape
            pos = torch.arange(t, device=token_ids.device).unsqueeze(0).expand(b, t)
            pad_mask = token_ids == 0
            x = self.tok(token_ids) + self.pos(pos)
            x = self.norm(self.enc(x, src_key_padding_mask=pad_mask))
            valid = (~pad_mask).float().unsqueeze(-1)
            pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            return x, pooled, pad_mask

    class ObuntuGrounder(nn.Module):
        def __init__(self):
            super().__init__()
            c1, c2, c3, c4 = vis_dims
            # Stride-4 stem
            self.stem = nn.Sequential(
                nn.Conv2d(3, c1 // 2, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, c1 // 2),
                nn.GELU(),
                nn.Conv2d(c1 // 2, c1, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, c1),
                nn.GELU(),
            )
            self.stage1 = nn.Sequential(ConvNeXtBlock(c1), ConvNeXtBlock(c1))
            self.down2 = nn.Sequential(nn.Conv2d(c1, c2, 2, stride=2), nn.GroupNorm(8, c2))
            self.stage2 = nn.Sequential(ConvNeXtBlock(c2), ConvNeXtBlock(c2), ConvNeXtBlock(c2))
            self.down3 = nn.Sequential(nn.Conv2d(c2, c3, 2, stride=2), nn.GroupNorm(8, c3))
            self.stage3 = nn.Sequential(ConvNeXtBlock(c3), ConvNeXtBlock(c3), ConvNeXtBlock(c3), ConvNeXtBlock(c3))
            self.down4 = nn.Sequential(nn.Conv2d(c3, c4, 2, stride=2), nn.GroupNorm(8, c4))
            self.stage4 = nn.Sequential(ConvNeXtBlock(c4), ConvNeXtBlock(c4))

            self.text = TextEncoder(dim=d_text)
            self.txt_to_c4 = nn.Linear(d_text, c4)
            self.txt_to_c3 = nn.Linear(d_text, c3)
            self.xattn4 = CrossAttnFusion(c4, n_heads=8)
            self.xattn3 = CrossAttnFusion(c3, n_heads=8)

            # FiLM conditioning at stride 8 & stride 4
            self.film2 = nn.Linear(d_text, c2 * 2)
            self.film1 = nn.Linear(d_text, c1 * 2)

            # FPN top-down decoder to H/4 x W/4
            fpn_dim = 192
            self.lat4 = nn.Conv2d(c4, fpn_dim, 1)
            self.lat3 = nn.Conv2d(c3, fpn_dim, 1)
            self.lat2 = nn.Conv2d(c2, fpn_dim, 1)
            self.lat1 = nn.Conv2d(c1, fpn_dim, 1)
            self.smooth = nn.Sequential(
                nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1),
                nn.GroupNorm(8, fpn_dim),
                nn.GELU(),
                ConvNeXtBlock(fpn_dim),
            )

            # Spatial heads: heatmap (1), sub-pixel offset (2), normalized box wh (2)
            self.head_hm = nn.Conv2d(fpn_dim, 1, kernel_size=1)
            self.head_off = nn.Conv2d(fpn_dim, 2, kernel_size=1)
            self.head_wh = nn.Conv2d(fpn_dim, 2, kernel_size=1)
            # Initialize heatmap bias for focal loss stability
            nn.init.constant_(self.head_hm.bias, -2.5)

        def forward(self, image: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            txt_seq, txt_pool, txt_pad = self.text(token_ids)

            f1 = self.stage1(self.stem(image))
            g1, b1 = self.film1(txt_pool).chunk(2, dim=-1)
            f1 = f1 * (1.0 + g1[:, :, None, None]) + b1[:, :, None, None]

            f2 = self.stage2(self.down2(f1))
            g2, b2 = self.film2(txt_pool).chunk(2, dim=-1)
            f2 = f2 * (1.0 + g2[:, :, None, None]) + b2[:, :, None, None]

            f3 = self.stage3(self.down3(f2))
            f3 = self.xattn3(f3, self.txt_to_c3(txt_seq), txt_pad)

            f4 = self.stage4(self.down4(f3))
            f4 = self.xattn4(f4, self.txt_to_c4(txt_seq), txt_pad)

            p4 = self.lat4(f4)
            p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
            p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
            out = self.smooth(p1)

            hm_logits = self.head_hm(out).squeeze(1)          # (B, H/4, W/4)
            offsets = torch.sigmoid(self.head_off(out))       # (B, 2, H/4, W/4)
            wh = torch.sigmoid(self.head_wh(out))             # (B, 2, H/4, W/4)
            return hm_logits, offsets, wh

    return ObuntuGrounder()


def centernet_focal_loss(logits, target):
    import torch
    import torch.nn.functional as F

    # float32 log-sigmoids. In float16, 1 - 1e-6 rounds to 1.0, so a confident hit (logit >= ~9) gave
    # log(0) * 0 = NaN in neg_loss (grounder v4, epoch 5).
    logits = logits.float()
    target = target.float()
    prob = torch.sigmoid(logits)
    pos_mask = target.eq(1.0).float()
    neg_weights = torch.pow(1.0 - target, 4.0)
    pos_loss = -F.logsigmoid(logits) * torch.pow(1.0 - prob, 2.0) * pos_mask
    neg_loss = -F.logsigmoid(-logits) * torch.pow(prob, 2.0) * neg_weights * (1.0 - pos_mask)
    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def _items_from_manifest(
    manifest: dict[str, Any],
    get_jpg: Any,
    max_pairs_per_screen: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    for split, out, drop_held_out in (("train", train_items, True), ("val", val_items, False)):
        # the cap is a training choice: a capped val set made v4's score incomparable with v3's
        limit = max_pairs_per_screen if split == "train" else None
        for rec in manifest.get(split, []):
            jpg = get_jpg(rec["img"])
            if not jpg:
                continue
            app = str(rec.get("app") or "")
            if drop_held_out and is_held_out_app(app):
                continue
            for txt, bb in (rec.get("pairs") or [])[:limit]:
                out.append({"jpg": jpg, "text": str(txt), "bbox": tuple(float(v) for v in bb), "app": app})
    return train_items, val_items, len(manifest.get("train", []))


def load_from_tar_archive(
    tar_path: pathlib.Path,
    max_pairs_per_screen: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Load pre-packed JPEG screens + (text, bbox) pairs from a local tar.gz archive."""
    img_bytes: dict[str, bytes] = {}
    manifest: dict[str, Any] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            raw = f.read()
            if member.name == "manifest.json":
                manifest = json.loads(raw.decode("utf-8"))
            else:
                img_bytes[member.name] = raw
    return _items_from_manifest(manifest, img_bytes.get, max_pairs_per_screen)


def load_from_extracted_dir(
    root: pathlib.Path,
    max_pairs_per_screen: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Same as load_from_tar_archive, for the archive already unpacked (Kaggle auto-extracts uploads)."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    root_r = root.resolve()

    def get_jpg(rel: str) -> bytes | None:
        path = (root / rel).resolve()
        if root_r not in path.parents or not path.is_file():
            return None
        return path.read_bytes()

    return _items_from_manifest(manifest, get_jpg, max_pairs_per_screen)


def find_packed_dataset(input_root: pathlib.Path = pathlib.Path("/kaggle/input")) -> tuple[str, pathlib.Path | None]:
    """Locate the packed grounder data: ("tar", path) or ("dir", root with manifest.json), else ("", None)."""
    tar_env = os.environ.get("OBUNTU_GROUNDER_TAR", "").strip()
    if tar_env and pathlib.Path(tar_env).is_file():
        return "tar", pathlib.Path(tar_env)
    dir_env = os.environ.get("OBUNTU_GROUNDER_DIR", "").strip()
    if dir_env and (pathlib.Path(dir_env) / "manifest.json").is_file():
        return "dir", pathlib.Path(dir_env)
    if input_root.is_dir():
        for cand in sorted(input_root.rglob("obuntu_grounder_linux.tar.gz")):
            return "tar", cand
        for man in sorted(input_root.rglob("manifest.json")):
            if (man.parent / "imgs").is_dir():
                return "dir", man.parent
    return "", None


# --------------------------------------------------------------------------------------------
# Multi-GPU: DistributedDataParallel launched by this script itself.
#
#   * >1 visible GPU and no LOCAL_RANK in the environment: the script re-executes itself under
#     `python -m torch.distributed.run --standalone --nproc_per_node=N`, one process per GPU.
#   * otherwise (1 GPU, CPU, or already a torchrun worker): single process / existing launcher.
#   * OBUNTU_NO_DDP=1 forces single-process training on cuda:0.
#
# `OBUNTU_GROUNDER_BS` stays the GLOBAL batch (default 24 per GPU). Each rank trains on
# OBUNTU_GROUNDER_BS // world_size samples, so on 2 x T4 the default is 2 x 24 = 48 samples per
# optimiser step: the same per-GPU batch and the same effective batch as the old DataParallel run.
# --------------------------------------------------------------------------------------------
def dist_env(env: Mapping[str, str] | None = None) -> tuple[int, int, int]:
    """(rank, local_rank, world_size) from the torch.distributed launcher environment."""
    e = os.environ if env is None else env
    return int(e.get("RANK", "0")), int(e.get("LOCAL_RANK", "0")), int(e.get("WORLD_SIZE", "1"))


def should_relaunch(n_gpus: int, env: Mapping[str, str] | None = None) -> bool:
    """True when this process should re-exec itself under torch.distributed.run."""
    e = os.environ if env is None else env
    return n_gpus > 1 and "LOCAL_RANK" not in e and e.get("OBUNTU_NO_DDP", "") != "1"


def ddp_launch_command(python: str, script: str, n_gpus: int, argv: Sequence[str] = ()) -> list[str]:
    return [python, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}", script, *argv]


def per_rank_batch(global_bs: int, world: int) -> int:
    """Per-rank micro-batch for a requested global batch (never below 1)."""
    return max(1, int(global_bs) // max(1, int(world)))


def steps_per_epoch(n_items: int, per_rank_bs: int, world: int) -> int:
    return max(1, n_items // (per_rank_bs * world))


def rank_epoch_indices(n_items: int, per_rank_bs: int, rank: int, world: int, epoch: int, seed: int = 0) -> np.ndarray:
    """Item indices this rank trains on during `epoch`, as consecutive per-step chunks of `per_rank_bs`.

    All ranks derive the same epoch permutation from (seed, epoch) and take disjoint columns of each
    global batch, so ranks never see the same item in one step and every rank gets the same number of
    steps (DDP needs that). Leftover items (n_items % global_bs) are dropped for the epoch. If the
    dataset is smaller than one global batch, items are drawn with replacement instead.
    """
    global_bs = per_rank_bs * world
    rs = np.random.RandomState((int(seed) + int(epoch)) % (2**32))
    if n_items < global_bs:
        return rs.randint(0, max(1, n_items), size=global_bs).reshape(1, world, per_rank_bs)[:, rank, :].reshape(-1)
    steps = n_items // global_bs
    perm = rs.permutation(n_items)[: steps * global_bs]
    return perm.reshape(steps, world, per_rank_bs)[:, rank, :].reshape(-1)


def loader_workers(world: int, cpu_count: int | None = None, cap: int = 4) -> int:
    """DataLoader workers per rank: min(4, cpu_count), shared fairly between the ranks on one machine."""
    cpus = (os.cpu_count() or 1) if cpu_count is None else cpu_count
    return max(1, min(cap, cpus // max(1, world)))


class RankEpochSampler:
    """Yields (epoch, item_index) for this rank; the epoch rides along so workers can seed augmentation."""

    def __init__(self, n_items: int, per_rank_bs: int, rank: int, world: int, seed: int = 0) -> None:
        self.n_items, self.per_rank_bs, self.rank, self.world, self.seed = n_items, per_rank_bs, rank, world, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return steps_per_epoch(self.n_items, self.per_rank_bs, self.world) * self.per_rank_bs

    def __iter__(self) -> Iterator[tuple[int, int]]:
        idx = rank_epoch_indices(self.n_items, self.per_rank_bs, self.rank, self.world, self.epoch, self.seed)
        return iter([(self.epoch, int(i)) for i in idx])


def build_sample(
    it: dict[str, Any],
    augment: bool,
    rng: random.Random,
    img_w: int,
    img_h: int,
    hm_w: int,
    hm_h: int,
) -> dict[str, np.ndarray]:
    """Decode + augment ONE training pair on the CPU. The image stays uint8 HWC (normalised on the GPU)."""
    from PIL import Image

    im = Image.open(io.BytesIO(it["jpg"])).convert("RGB")
    x0, y0, x1, y1 = it["bbox"]
    # Multi-scale random crop augmentation (50% of steps) teaches zoomed & full-screen invariance
    if augment and rng.random() < 0.5:
        scale = rng.uniform(0.45, 0.90)
        cw = max(scale, (x1 - x0) * 1.4)
        ch = max(scale, (y1 - y0) * 1.4)
        cw, ch = min(1.0, cw), min(1.0, ch)
        lo_x = max(0.0, x1 - cw)
        hi_x = min(1.0 - cw, x0)
        lo_y = max(0.0, y1 - ch)
        hi_y = min(1.0 - ch, y0)
        if hi_x >= lo_x and hi_y >= lo_y:
            rx0 = rng.uniform(lo_x, hi_x)
            ry0 = rng.uniform(lo_y, hi_y)
            im = im.crop((
                int(rx0 * img_w), int(ry0 * img_h),
                max(int(rx0 * img_w) + 8, int((rx0 + cw) * img_w)),
                max(int(ry0 * img_h) + 8, int((ry0 + ch) * img_h)),
            )).resize((img_w, img_h), Image.Resampling.BILINEAR)
            x0 = (x0 - rx0) / cw
            x1 = (x1 - rx0) / cw
            y0 = (y0 - ry0) / ch
            y1 = (y1 - ry0) / ch
    # Brightness jitter is applied on the GPU: the factor travels with the sample (1.0 = untouched).
    jit = rng.uniform(0.88, 1.12) if (augment and rng.random() < 0.25) else 1.0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hm, ix, iy, dx, dy = make_gaussian_heatmap(cx, cy, hm_w, hm_h, sigma=2.2)
    # Mark exact integer peak as 1.0 for CenterNet focal loss
    hm[iy, ix] = 1.0
    return {
        "img": np.array(im, dtype=np.uint8),  # (H, W, 3), writable copy
        "jit": np.float32(jit),
        "tok": np.asarray(encode_text_bytes(it["text"]), dtype=np.int64),
        "hm": hm,
        "ix": np.int64(ix),
        "iy": np.int64(iy),
        "off": np.asarray((dx, dy), dtype=np.float32),
        "wh": np.asarray((max(0.005, x1 - x0), max(0.005, y1 - y0)), dtype=np.float32),
    }


class GroundDataset:
    """Map-style dataset for torch.utils.data.DataLoader (duck-typed so this module imports without torch).

    Keys are ints (eval) or (epoch, index) tuples from RankEpochSampler (train); augmentation is seeded
    from (seed, epoch, index) so it is reproducible whatever the worker count.
    """

    def __init__(self, items: list[dict[str, Any]], augment: bool, img_w: int, img_h: int, hm_w: int, hm_h: int, seed: int = 42) -> None:
        self.items, self.augment, self.seed = items, augment, seed
        self.img_w, self.img_h, self.hm_w, self.hm_h = img_w, img_h, hm_w, hm_h

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: Any) -> dict[str, np.ndarray]:
        epoch, idx = key if isinstance(key, tuple) else (0, int(key))
        rng = random.Random((self.seed << 56) | (int(epoch) << 32) | int(idx))
        return build_sample(self.items[idx], self.augment, rng, self.img_w, self.img_h, self.hm_w, self.hm_h)


def normalize_on_gpu(img_u8: Any, jit: Any) -> Any:
    """uint8 (B, H, W, 3) -> float32 NCHW in [-1, 1] with channels_last strides (the NHWC bytes stay put).

    Same arithmetic, in the same order, as the old numpy path, so the non-augmented result is bit-exact.
    """
    x = img_u8.permute(0, 3, 1, 2).float()
    x = x.div_(x.new_full((), 255.0))  # a tensor divisor is a true IEEE divide; div_(255.0) multiplies by 1/255 on CUDA
    x = x.mul_(jit.view(-1, 1, 1, 1)).clamp_(0.0, 1.0)
    return x.sub_(0.5).mul_(2.0)


def make_loader(torch: Any, dataset: Any, cuda: bool, num_workers: int, **kwargs: Any) -> Any:
    extra: dict[str, Any] = {}
    if num_workers > 0:
        extra.update(persistent_workers=True, prefetch_factor=4)
    return torch.utils.data.DataLoader(dataset, num_workers=num_workers, pin_memory=cuda, **extra, **kwargs)


def _script_path() -> str | None:
    f = globals().get("__file__")
    return os.path.abspath(f) if f else None


def maybe_relaunch_ddp(torch: Any) -> int | None:
    """Re-exec under torch.distributed.run when several GPUs are visible. Returns its exit code, or None."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not should_relaunch(n_gpus):
        return None
    script = _script_path()
    if script is None:
        print("Cannot locate the script file for a DDP relaunch; training on one GPU.", flush=True)
        return None
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // n_gpus)))
    cmd = ddp_launch_command(sys.executable, script, n_gpus, sys.argv[1:])
    print(f"Launching DDP on {n_gpus} GPUs: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, env=env)


def window_is_broken(bad_steps: float, steps: int) -> bool:
    """More than half of a window's losses were NaN/inf. A few are normal (GradScaler skips them and lowers the
    scale); a run of them means the weights or the scale are gone and will not recover by themselves."""
    return steps > 0 and bad_steps > 0.5 * steps


def should_stop(elapsed_min: float, epoch_min: float, budget_min: float, stale: int, patience: int) -> str:
    """Reason to stop before the next epoch ("" = keep going): no time left for one more epoch, or plateau."""
    if budget_min > 0 and elapsed_min + epoch_min > budget_min:
        return "time_budget"
    if patience > 0 and stale >= patience:
        return "plateau"
    return ""


def parse_ema_decays(spec: str) -> tuple[float, ...]:
    """"0.9985,0.9998" -> (0.9985, 0.9998). Empty means no EMA. Each decay must be in (0, 1)."""
    out: list[float] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        d = float(part)
        if not 0.0 < d < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {d}")
        if d not in out:
            out.append(d)
    return tuple(out)


def ema_name(decay: float) -> str:
    return f"ema{decay:g}"


def ema_decay_at(step: int, decay: float) -> float:
    """Decay used at optimizer step `step` (1-based): ramps up as (1+t)/(10+t) so early random weights wash
    out fast, then holds at `decay`. Its averaging horizon is about 1/(1-decay) steps."""
    return min(decay, (1.0 + step) / (10.0 + step))


def ema_update_(torch: Any, ema_tensors: Sequence[Any], tensors: Sequence[Any], decay: float) -> None:
    """In place: ema <- decay * ema + (1 - decay) * current, for every pair of tensors."""
    with torch.no_grad():
        torch._foreach_lerp_(list(ema_tensors), list(tensors), 1.0 - decay)


def best_weights(best: Mapping[str, float]) -> str:
    """Name of the highest-scoring weight set; ties go to "raw", then to the earlier EMA."""
    order = sorted(best, key=lambda k: (k != "raw",))
    return max(order, key=lambda k: best[k])


def main() -> int:
    rank, local_rank, world = dist_env()
    if "LOCAL_RANK" not in os.environ and os.environ.get("OBUNTU_SKIP_PIP", "") != "1":
        # Only the launching process installs packages; DDP workers inherit the environment.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "datasets>=2.18,<4.0", "pillow", "onnx", "onnxscript", "onnxruntime"],
            check=True,
        )
    import torch
    rc = maybe_relaunch_ddp(torch)
    if rc is not None:
        return rc
    import torch.nn.functional as F
    from PIL import Image

    def log(*args: Any) -> None:
        if rank == 0:
            print(*args, flush=True)

    cuda = torch.cuda.is_available()
    ddp = world > 1
    dist = None
    if ddp:
        import torch.distributed as dist  # noqa: F811
        if cuda:
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
        kwargs: dict[str, Any] = {"backend": "nccl" if cuda else "gloo", "timeout": datetime.timedelta(hours=3)}
        if cuda:
            kwargs["device_id"] = device
        try:
            dist.init_process_group(**kwargs)
        except TypeError:  # torch without device_id
            kwargs.pop("device_id", None)
            dist.init_process_group(**kwargs)
    else:
        device = torch.device("cuda" if cuda else "cpu")

    def barrier() -> None:
        if ddp:
            if cuda:
                dist.barrier(device_ids=[local_rank])
            else:
                dist.barrier()

    work = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    out_dir = work / "obuntu-grounder"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_ddp_cache"

    n_gpus = world if ddp else (1 if cuda else 0)
    use_bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
    log(f"Device: {gpu_name} (n_gpus={n_gpus}, world_size={world}) | AMP={amp_dtype} | res={IMG_W}x{IMG_H}")

    max_screens = int(os.environ.get("OBUNTU_GROUNDER_SCREENS", "6000"))
    max_pairs_per_screen = int(os.environ.get("OBUNTU_GROUNDER_PAIRS_PER_SCREEN", "12"))
    epochs = int(os.environ.get("OBUNTU_GROUNDER_EPOCHS", "12"))
    batch_size = int(os.environ.get("OBUNTU_GROUNDER_BS", str(24 * max(1, n_gpus))))  # GLOBAL batch, split across ranks
    rank_bs = per_rank_batch(batch_size, world)
    global_bs = rank_bs * world
    log(f"Batch: {rank_bs} samples/rank x {world} rank(s) = {global_bs} samples per optimiser step")
    lr = float(os.environ.get("OBUNTU_GROUNDER_LR", "4e-4"))

    rng = random.Random(42)
    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    seen_screens = 0

    kind, packed = find_packed_dataset()
    if not kind and os.environ.get("OBUNTU_GROUNDER_REQUIRE_PACKED", "") == "1":
        # Streaming GroundCUA's ~56k small files from the HF Hub hits HTTP 429 and yields 0 pairs.
        raise SystemExit("packed grounder dataset not found under /kaggle/input; refusing to stream from HF")
    if kind == "tar":
        log(f"Loading pre-packed permissive Linux archive: {packed}")
        train_items, val_items, seen_screens = load_from_tar_archive(packed, max_pairs_per_screen=max_pairs_per_screen)
    elif kind == "dir":
        log(f"Loading pre-packed permissive Linux dataset (extracted): {packed}")
        train_items, val_items, seen_screens = load_from_extracted_dir(packed, max_pairs_per_screen=max_pairs_per_screen)
    elif rank == 0:  # streaming fallback: one rank hits the Hub, the others read its pickle below
        from datasets import load_dataset

        print(f"Streaming MIT ServiceNow/GroundCUA (up to {max_screens} screens, excluding 6 held-out apps)...", flush=True)
        ds = load_dataset("ServiceNow/GroundCUA", split="train", streaming=True)
        for row in ds:
            app = str(row.get("application") or row.get("app") or "")
            im = row.get("image")
            if im is None:
                continue
            if isinstance(im, dict) and im.get("bytes"):
                im = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
            elif not isinstance(im, Image.Image):
                continue
            else:
                im = im.convert("RGB")
            orig_w, orig_h = im.size
            if orig_w < 320 or orig_h < 200:
                continue

            elems = row.get("elements") or row.get("annotations") or []
            if isinstance(elems, str):
                try:
                    elems = json.loads(elems)
                except Exception:
                    elems = []
            valid_pairs = []
            for el in elems:
                if not isinstance(el, dict):
                    continue
                txt = str(el.get("instruction") or el.get("text") or el.get("name") or "").strip()
                bb = el.get("bbox") or el.get("box")
                if not txt or len(txt) < 2 or not bb or len(bb) != 4:
                    continue
                x0, y0, x1, y1 = [float(v) for v in bb]
                if max(x0, y0, x1, y1) > 1.5:
                    x0, x1 = x0 / orig_w, x1 / orig_w
                    y0, y1 = y0 / orig_h, y1 / orig_h
                if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > 1.0 or y1 > 1.0:
                    continue
                valid_pairs.append((txt, (x0, y0, x1, y1)))
            if not valid_pairs:
                continue

            small = im.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=88)
            jpg = buf.getvalue()

            rng.shuffle(valid_pairs)
            picked = valid_pairs[:max_pairs_per_screen]
            bucket = val_items if is_held_out_app(app) else train_items
            if bucket is val_items and len(val_items) >= 1500:
                continue
            for txt, bb in picked:
                bucket.append({"jpg": jpg, "text": txt, "bbox": bb, "app": app})
            if bucket is train_items:
                seen_screens += 1
                if seen_screens % 500 == 0:
                    print(f"  loaded {seen_screens} train screens ({len(train_items)} pairs, {len(val_items)} unseen-app val pairs)", flush=True)
                if seen_screens >= max_screens:
                    break

    if ddp and not kind:
        shared = cache_dir / "streamed_items.pkl"
        if rank == 0:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(shared, "wb") as fh:
                pickle.dump((train_items, val_items, seen_screens), fh, protocol=pickle.HIGHEST_PROTOCOL)
        barrier()
        if rank != 0:
            with open(shared, "rb") as fh:
                train_items, val_items, seen_screens = pickle.load(fh)
    log(f"Dataset ready: train_pairs={len(train_items)}, unseen_app_val_pairs={len(val_items)}")
    if len(train_items) < 100:
        raise RuntimeError("Too few training pairs loaded from GroundCUA")

    model = build_model().to(device)
    # channels_last for the conv trunk; the uint8 NHWC batches are viewed as channels_last NCHW for free.
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"ObuntuGrounder 100% from-scratch params: {n_params / 1e6:.2f}M")
    # EMA copies live on rank 0 only (DDP keeps every rank's weights identical). All tensors are float:
    # the model has GroupNorm/LayerNorm only, so there are no integer running-stat buffers to skip.
    ema_decays = parse_ema_decays(os.environ.get("OBUNTU_GROUNDER_EMA_DECAYS", "0.9985,0.9998"))
    emas: dict[str, tuple[float, Any]] = {}
    if rank == 0:
        for d in ema_decays:
            m = copy.deepcopy(model).requires_grad_(False)
            emas[ema_name(d)] = (d, m)
    live_tensors = list(model.state_dict().values())
    ema_tensors = {name: list(m.state_dict().values()) for name, (_, m) in emas.items()}
    if emas:
        log(f"EMA weights: {', '.join(emas)}")
    train_model: Any = model
    if ddp:
        import inspect

        from torch.nn.parallel import DistributedDataParallel as DDP

        ddp_kwargs: dict[str, Any] = {}
        if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
            ddp_kwargs["forward_sync_buffers"] = False  # no rank-local buffers; replaces broadcast_buffers=False
        else:
            ddp_kwargs["broadcast_buffers"] = False
        train_model = DDP(
            model,
            device_ids=[local_rank] if cuda else None,
            output_device=local_rank if cuda else None,
            bucket_cap_mb=50,
            gradient_as_bucket_view=True,
            **ddp_kwargs,
        )
        if cuda and amp_dtype == torch.float16:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

            train_model.register_comm_hook(None, default_hooks.fp16_compress_hook)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, **({"fused": True} if cuda else {}))
    steps_per_ep = steps_per_epoch(len(train_items), rank_bs, world)
    total_steps = steps_per_ep * epochs
    warmup = max(50, int(total_steps * 0.06))
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    hm_w, hm_h = IMG_W // STRIDE, IMG_H // STRIDE

    # JPEG decode + crop augmentation run in DataLoader workers and produce uint8 batches in pinned
    # memory; normalisation and brightness jitter happen on the GPU.
    n_workers = int(os.environ.get("OBUNTU_GROUNDER_WORKERS", str(loader_workers(world))))
    train_sampler = RankEpochSampler(len(train_items), rank_bs, rank, world, seed=42)
    train_loader = make_loader(
        torch, GroundDataset(train_items, True, IMG_W, IMG_H, hm_w, hm_h, seed=42), cuda, n_workers,
        batch_size=rank_bs, sampler=train_sampler, drop_last=True,
    )
    val_loader = None
    if rank == 0 and val_items:
        val_loader = make_loader(
            torch, GroundDataset(val_items, False, IMG_W, IMG_H, hm_w, hm_h), cuda, min(2, n_workers),
            batch_size=global_bs, shuffle=False,
        )

    def to_device(batch: dict[str, Any]):
        imgs = normalize_on_gpu(batch["img"].to(device, non_blocking=True), batch["jit"].to(device, non_blocking=True))
        return (
            imgs,
            batch["tok"].to(device, non_blocking=True),
            batch["hm"].to(device, non_blocking=True),
            batch["ix"].to(device, non_blocking=True),
            batch["iy"].to(device, non_blocking=True),
            batch["off"].to(device, non_blocking=True),
            batch["wh"].to(device, non_blocking=True),
        )

    @torch.no_grad()
    def evaluate(items: list[dict[str, Any]], net: Any = None) -> dict[str, float]:
        """Rank 0 only, on an unwrapped module (no collectives): the live model or an EMA copy."""
        net = model if net is None else net
        if not items or val_loader is None:
            return {"hit_acc": 0.0, "n": 0}
        net.eval()
        hits = 0
        seen = 0
        for batch in val_loader:
            imgs, toks, *_ = to_device(batch)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=cuda):
                hm_logits, pred_off, _ = net(imgs, toks)
            hm_np = hm_logits.float().cpu().numpy()
            off_np = pred_off.float().cpu().numpy()
            chunk = items[seen : seen + hm_np.shape[0]]
            for bi, it in enumerate(chunk):
                px, py, _ = decode_heatmap_point(hm_np[bi], off_np[bi])
                x0, y0, x1, y1 = it["bbox"]
                if x0 <= px <= x1 and y0 <= py <= y1:
                    hits += 1
            seen += hm_np.shape[0]
        return {"hit_acc": round(hits / len(items), 4), "n": len(items)}

    best_acc = -1.0
    step = 0
    t0 = time.time()
    best_by: dict[str, float] = {"raw": -1.0, **{name: -1.0 for name in emas}}
    best_states: dict[str, Any] = {}
    # Kaggle sessions end hard (~12 h incl. setup): stop early enough to always reach the export below.
    budget_min = float(os.environ.get("OBUNTU_GROUNDER_BUDGET_MIN", "600"))
    # Unseen-app accuracy plateaus long before train loss does (the 2xT4 run: +0.2 pts over the last
    # 4 epochs while loss fell 0.27), so stop after `patience` epochs without a real gain.
    patience = int(os.environ.get("OBUNTU_GROUNDER_PATIENCE", "3"))
    min_gain = float(os.environ.get("OBUNTU_GROUNDER_MIN_GAIN", "0.002"))
    stale = 0
    guard_every = int(os.environ.get("OBUNTU_GROUNDER_GUARD_EVERY", "200"))
    good = {k: v.detach().clone() for k, v in model.state_dict().items()}
    win_bad = torch.zeros((), device=device)
    recoveries = 0
    for ep in range(1, epochs + 1):
        train_model.train()
        train_sampler.set_epoch(ep)
        ep_bad = torch.zeros((), device=device)
        ep_loss = torch.zeros((), device=device)  # accumulated on the GPU: no per-step host sync
        n_batches = 0
        t_ep = time.time()
        for batch in train_loader:
            step += 1
            if step < warmup:
                cur_lr = lr * step / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            imgs, toks, hms, ixs, iys, offs, whs = to_device(batch)
            b_idx = torch.arange(imgs.shape[0], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=cuda):
                hm_logits, pred_off, pred_wh = train_model(imgs, toks)
                loss_hm = centernet_focal_loss(hm_logits, hms)
                loss_off = F.l1_loss(pred_off[b_idx, :, iys, ixs], offs)
                loss_wh = F.l1_loss(pred_wh[b_idx, :, iys, ixs], whs)
                loss = loss_hm + 1.0 * loss_off + 2.0 * loss_wh

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            for name, (d, _) in emas.items():
                ema_update_(torch, ema_tensors[name], live_tensors, ema_decay_at(step, d))

            l_det = loss.detach().float()
            bad = (~torch.isfinite(l_det)).float()
            ep_loss += torch.nan_to_num(l_det, nan=0.0, posinf=0.0, neginf=0.0)
            ep_bad += bad
            win_bad += bad
            n_batches += 1

            if step % guard_every == 0:
                if ddp:
                    dist.all_reduce(win_bad)
                if window_is_broken(float(win_bad), guard_every * world):
                    recoveries += 1
                    log(json.dumps({"recovered": recoveries, "step": step, "bad": int(win_bad)}))
                    if recoveries > 5:
                        raise SystemExit("training keeps diverging; the best checkpoint so far is saved")
                    model.load_state_dict(good)
                    for _, m in emas.values():  # the averages may hold NaN/inf from the broken window
                        m.load_state_dict(good)
                    opt.state.clear()
                    scaler = torch.amp.GradScaler("cuda", enabled=scaler.is_enabled())
                elif float(win_bad) == 0:
                    good = {k: v.detach().clone() for k, v in model.state_dict().items()}
                win_bad.zero_()

        if ddp:
            dist.all_reduce(ep_loss)  # every rank has the same number of batches
            ep_loss /= world
            dist.all_reduce(ep_bad)
        ep_loss_v = float(ep_loss)
        train_s = time.time() - t_ep
        ev = evaluate(val_items) if rank == 0 else {"hit_acc": 0.0, "n": 0}
        ev_by = {"raw": ev["hit_acc"]}
        if rank == 0:
            for name, (_, m) in emas.items():
                ev_by[name] = evaluate(val_items, m)["hit_acc"]
        log(json.dumps({
            "epoch": ep, "of": epochs,
            "loss": round(ep_loss_v / max(1.0, n_batches - float(ep_bad) / world), 4),
            "bad_steps": int(ep_bad),
            "unseen_app_acc": ev["hit_acc"], "val_n": ev["n"],
            **({"ema_acc": {k: v for k, v in ev_by.items() if k != "raw"}} if emas else {}),
            "samples_s": round(n_batches * global_bs / max(1e-6, train_s), 1),
            "min": round((time.time() - t0) / 60.0, 1),
        }))
        if rank == 0:
            # Plateau and early stopping follow the best of raw and EMA weights.
            ep_best = max(ev_by.values())
            stale = 0 if ep_best >= best_acc + min_gain else stale + 1
            best_acc = max(best_acc, ep_best)
            nets = {"raw": model, **{name: m for name, (_, m) in emas.items()}}
            for name, acc in ev_by.items():
                if acc >= best_by[name]:
                    best_by[name] = acc
                    best_states[name] = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in nets[name].state_dict().items()}
                    fname = "obuntu-grounder.pt" if name == "raw" else f"obuntu-grounder-{name}.pt"
                    torch.save(best_states[name], out_dir / fname)
        barrier()  # ranks wait here while rank 0 evaluates and checkpoints
        elapsed_min = (time.time() - t0) / 60.0
        epoch_min = elapsed_min / ep
        stop_reason = should_stop(elapsed_min, epoch_min, budget_min, stale, patience) if rank == 0 else ""
        stop_t = torch.tensor([1.0 if stop_reason else 0.0], device=device)
        if ddp:
            dist.broadcast(stop_t, src=0)  # every rank leaves the loop on the same epoch
        if float(stop_t) > 0 and ep < epochs:
            log(json.dumps({"early_stop": stop_reason or "rank0", "epoch": ep, "best_unseen_app_acc": best_acc}))
            break

    if rank == 0:
        raw_mod = train_model.module if hasattr(train_model, "module") else train_model  # unwrap DDP
        exported = best_weights(best_by) if best_states else "raw"
        best_state = best_states.get(exported)
        if best_state is not None:
            raw_mod.load_state_dict(best_state)
        raw_mod.eval().cpu().to(memory_format=torch.contiguous_format)

        # Export standard ONNX + dynamic int8 ONNX
        onnx_path = out_dir / "obuntu-grounder.onnx"
        dummy_img = torch.randn(1, 3, IMG_H, IMG_W)
        dummy_tok = torch.ones(1, MAX_TEXT_LEN, dtype=torch.long)
        torch.onnx.export(
            raw_mod,
            (dummy_img, dummy_tok),
            str(onnx_path),
            input_names=["image", "token_ids"],
            output_names=["heatmap_logits", "offsets", "box_wh"],
            dynamic_axes={"image": {0: "batch"}, "token_ids": {0: "batch"}, "heatmap_logits": {0: "batch"}, "offsets": {0: "batch"}, "box_wh": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        int8_path = out_dir / "obuntu-grounder.int8.onnx"
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
        except Exception as exc:  # noqa: BLE001
            print(f"Dynamic int8 export skipped: {exc}", flush=True)

        meta = {
            "name": "obuntu-grounder",
            "from_scratch": True,
            "license": "MIT",
            "params": n_params,
            "input_width": IMG_W,
            "input_height": IMG_H,
            "stride": STRIDE,
            "max_text_len": MAX_TEXT_LEN,
            "train_screens": seen_screens,
            "train_pairs": len(train_items),
            "gpus": world,
            "global_batch": global_bs,
            "best_unseen_app_acc": best_acc,
            "best_unseen_app_acc_by_weights": best_by,
            "exported_weights": exported,
            "ema_decays": list(ema_decays),
            "train_minutes": round((time.time() - t0) / 60.0, 1),
        }
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
        (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("DONE:", json.dumps(meta, indent=2), flush=True)
    barrier()
    if ddp:
        if rank == 0:
            import shutil

            shutil.rmtree(cache_dir, ignore_errors=True)
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
