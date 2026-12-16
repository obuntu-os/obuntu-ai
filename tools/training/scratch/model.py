"""obuntu-enc: Obuntu's from-scratch tiny text encoder (random init, weights 100 % ours).

Pre-LN transformer encoder, learned absolute positions, GELU, tied MLM decoder. ~17 M parameters at
the default size (6 layers, d=384, 6 heads, FFN 1536, 16k WordPiece vocab, 128 positions).
Attention uses PyTorch SDPA in training and an explicit matmul/softmax path for ONNX export
(`export_mode=True`), which exports cleanly to opset 17 and quantises with onnxruntime dynamic int8.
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

    def to_dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.h, self.dh = c.heads, c.d // c.heads
        self.ln1, self.ln2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.proj = nn.Linear(c.d, c.d)
        self.fc1, self.fc2 = nn.Linear(c.d, c.ffn), nn.Linear(c.ffn, c.d)
        self.drop = nn.Dropout(c.dropout)
        self.p = c.dropout
        self.export_mode = False

    def attn(self, x, bias):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.export_mode:
            s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.dh)) + bias
            o = s.softmax(-1) @ v
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                               dropout_p=self.p if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(b, t, -1))

    def forward(self, x, bias):
        x = x + self.drop(self.attn(self.ln1(x), bias))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class Encoder(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d, padding_idx=c.pad_id)
        self.pos = nn.Embedding(c.max_pos, c.d)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.ln_f = nn.LayerNorm(c.d)
        self.apply(self._init)
        for b in self.blocks:   # GPT-2 style scaled init of residual projections
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def set_export_mode(self, on: bool = True):
        for b in self.blocks:
            b.export_mode = on

    def forward(self, input_ids, attention_mask):
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok(input_ids) + self.pos(pos))
        # additive key-padding bias (b, 1, 1, t): 0 for real tokens, -1e4 for padding
        bias = (1.0 - attention_mask[:, None, None, :].to(x.dtype)) * -1e4
        for blk in self.blocks:
            x = blk(x, bias)
        return self.ln_f(x)


class MLM(nn.Module):
    def __init__(self, c: EncConfig):
        super().__init__()
        self.enc = Encoder(c)
        self.dense = nn.Linear(c.d, c.d)
        self.ln = nn.LayerNorm(c.d)
        self.bias = nn.Parameter(torch.zeros(c.vocab))

    def forward(self, input_ids, attention_mask, labels):
        h = self.enc(input_ids, attention_mask)
        sel = labels != -100
        h = self.ln(F.gelu(self.dense(h[sel])))                 # only masked positions hit the vocab
        logits = h @ self.enc.tok.weight.t() + self.bias        # tied decoder
        return F.cross_entropy(logits.float(), labels[sel]), logits, sel


def mean_pool(h, attention_mask):
    m = attention_mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
