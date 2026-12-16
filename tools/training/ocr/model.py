"""Obuntu text recogniser: small CRNN + CTC. Input 1x32xW grayscale (W multiple of 4 after padding), output W/4 steps."""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from crops import CHARSET  # noqa: E402

import torch
import torch.nn as nn


def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, nclass: int = len(CHARSET) + 1, c=(32, 64, 128, 192), hid: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            cbr(1, c[0]), nn.MaxPool2d(2),                 # 16 x W/2
            cbr(c[0], c[1]), nn.MaxPool2d(2),              # 8 x W/4
            cbr(c[1], c[2]), cbr(c[2], c[2]), nn.MaxPool2d((2, 1)),   # 4 x W/4
            cbr(c[2], c[3]), cbr(c[3], c[3]), nn.MaxPool2d((2, 1)),   # 2 x W/4
        )
        self.proj = nn.Linear(c[3] * 2, 192)
        self.rnn = nn.GRU(192, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hid * 2, nclass)

    def forward(self, x):                                 # x: B,1,32,W in [-1,1]
        f = self.cnn(x)                                   # B,C,2,W/4
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        f, _ = self.rnn(torch.relu(self.proj(f)))
        return self.out(f)                                # B,T,nclass  (class 0 = blank)
