"""obuntu-enc: Obuntu's from-scratch tiny text encoder (random init, weights 100% ours).

Two compatible architecture revisions (selected via EncConfig.arch):
  * v1 (default for legacy checkpoints): Pre-LN transformer encoder, learned absolute positions,
    GELU FFN, tied MLM decoder (~17 M params at 6L/d=384).
  * v2 (Open-Neon / Gemma-4 / AttnRes inspired): RMSNorm, QK-Norm (q_norm, k_norm, scale-free
    v_norm) with unity attention scaling, Sandwich RMSNorm (pre+post), SwiGLU gated FFN, and
    Attention Residuals (learned depth-wise softmax over preceding layer states).

Attention uses PyTorch SDPA in training and an explicit matmul/softmax path for ONNX export
(`export_mode=True`), exporting cleanly to opset 17 and dynamic int8 for `obuntu-s1`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncConfig:
    vocab: int = 16384
    d: int = 384
    layers: int = 6
    heads: int = 6
    ffn: int = 1536
    max_pos: int = 128
    dropout: float = 0.1
    pad_id: int = 0
    arch: str = "v1"
    qk_norm: bool = False
    sandwich_norm: bool = False
    swiglu: bool = False
    attn_res: bool = False

    def __post_init__(self):
        if self.arch == "v2":
            self.qk_norm = True
            self.sandwich_norm = True
            self.swiglu = True
            self.attn_res = True

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """ONNX opset-17 friendly RMSNorm (basic pow/mean/sqrt/div ops only)."""

    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = xf / rms
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class AttentionResidual(nn.Module):
    """Depth-wise softmax residual mixing over preceding layer states (AttnRes, ONNX-exportable)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.key_norm = RMSNorm(dim, eps=eps, affine=True)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        # stack: (B, T, N, D)
        vals = torch.stack(states, dim=2)
        keys = self.key_norm(vals)
        logits = (keys * self.query).sum(dim=-1)          # (B, T, N)
        weights = logits.float().softmax(dim=-1).to(vals.dtype)
        return (vals * weights.unsqueeze(-1)).sum(dim=2)  # (B, T, D)


class Block(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.c = c
        self.h, self.dh = c.heads, c.d // c.heads
        norm_cls = RMSNorm if (c.arch == "v2" or c.sandwich_norm) else nn.LayerNorm
        self.ln1 = norm_cls(c.d)
        self.ln2 = norm_cls(c.d)
        self.post_ln1 = RMSNorm(c.d) if c.sandwich_norm else None
        self.post_ln2 = RMSNorm(c.d) if c.sandwich_norm else None
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.proj = nn.Linear(c.d, c.d)
        if c.qk_norm:
            self.q_norm = RMSNorm(self.dh, affine=True)
            self.k_norm = RMSNorm(self.dh, affine=True)
            self.v_norm = RMSNorm(self.dh, affine=False)
        else:
            self.q_norm = self.k_norm = self.v_norm = None
        if c.swiglu:
            # 2/3 of standard 4x FFN width keeps parameter count matched while adding gating
            inner = max(64, int(round((c.ffn * 2 / 3) / 64) * 64))
            self.fc_gate = nn.Linear(c.d, inner)
            self.fc_up = nn.Linear(c.d, inner)
            self.fc2 = nn.Linear(inner, c.d)
        else:
            self.fc1 = nn.Linear(c.d, c.ffn)
            self.fc2 = nn.Linear(c.ffn, c.d)
        self.drop = nn.Dropout(c.dropout)
        self.p = c.dropout
        self.export_mode = False

    def attn(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
            v = self.v_norm(v)
            scale = 1.0
        else:
            scale = 1.0 / math.sqrt(self.dh)
        if self.export_mode:
            s = (q @ k.transpose(-1, -2)) * scale + bias
            o = s.softmax(-1) @ v
        else:
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias.to(q.dtype),
                dropout_p=self.p if self.training else 0.0,
                scale=scale,
            )
        return self.proj(o.transpose(1, 2).reshape(b, t, -1))

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        if self.c.swiglu:
            return self.fc2(F.silu(self.fc_gate(x)) * self.fc_up(x))
        return self.fc2(F.gelu(self.fc1(x)))

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.ln1(x), bias)
        if self.post_ln1 is not None:
            a = self.post_ln1(a)
        x = x + self.drop(a)
        f = self.ffn(self.ln2(x))
        if self.post_ln2 is not None:
            f = self.post_ln2(f)
        return x + self.drop(f)


class Encoder(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d, padding_idx=c.pad_id)
        self.pos = nn.Embedding(c.max_pos, c.d)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.attn_res = nn.ModuleList(AttentionResidual(c.d) for _ in range(c.layers)) if c.attn_res else None
        self.ln_f = RMSNorm(c.d) if (c.arch == "v2" or c.sandwich_norm) else nn.LayerNorm(c.d)
        self.apply(self._init)
        for b in self.blocks:   # GPT-2 style scaled init of residual projections
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def set_export_mode(self, on: bool = True):
        for b in self.blocks:
            b.export_mode = on

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok(input_ids) + self.pos(pos))
        # additive key-padding bias (b, 1, 1, t): 0 for real tokens, -1e4 for padding
        bias = (1.0 - attention_mask[:, None, None, :].to(x.dtype)) * -1e4
        if self.attn_res is not None:
            states = [x]
            for blk, ar in zip(self.blocks, self.attn_res):
                h = ar(states)
                x = blk(h, bias)
                states.append(x)
        else:
            for blk in self.blocks:
                x = blk(x, bias)
        return self.ln_f(x)


class MLM(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.enc = Encoder(c)
        self.dense = nn.Linear(c.d, c.d)
        self.ln = RMSNorm(c.d) if c.arch == "v2" else nn.LayerNorm(c.d)
        self.bias = nn.Parameter(torch.zeros(c.vocab))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        h = self.enc(input_ids, attention_mask)
        sel = labels != -100
        h = self.ln(F.gelu(self.dense(h[sel])))                 # only masked positions hit the vocab
        logits = h @ self.enc.tok.weight.t() + self.bias        # tied decoder
        return F.cross_entropy(logits.float(), labels[sel]), logits, sel


def mean_pool(h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    m = attention_mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
