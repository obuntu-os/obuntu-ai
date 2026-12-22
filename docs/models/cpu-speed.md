# Small models on an ordinary CPU: where the time goes

Laptop i7-13850HX (AVX2 + AVX-VNNI, no AVX-512), Ubuntu's ONNX Runtime 1.23.2, 2026-12-22. The machine was very busy
(load 52-67 on 28 CPUs, 93-98% busy), so shares and ratios are usable and the milliseconds are not a quiet-machine
figure. Tool: `tools/bench/onnx_cpu.py` (`profile` and an interleaved `bench`; both print load and thread count).

    python3 tools/bench/onnx_cpu.py profile --model det=obuntu-screen-det-v1.onnx --threads 4
    python3 tools/bench/onnx_cpu.py bench --model old=a.onnx --model new=b.onnx --threads 4

## Per-operator profile of the shipped models

| Model | Input, threads, runs | ms/run | Operators (share of kernel time) |
|---|---|---|---|
| Screen detector (fp32) | 1024x576, 4, n=8 | 246 | Conv 74.8%, Gelu 10.9%, ReorderOutput 6.8%, ReorderInput 4.1% |
| OCR (int8) | 160x32 crop, 1, n=60 | 5.0 | QLinearConv 50.8%, GRU 40.9% |
| S1 router (int8) | 12 tokens, 2, n=100 | 5.6 | DynamicQuantizeMatMul 43.9%, Transpose 8.7%, LayerNorm 6.7%, Gelu 6.4%; 1.3 ms is outside the kernels |
| Actor-pointer (int8) | 30 elements x 40 tokens, 4, n=20 | 170 | DynamicQuantizeMatMul 64.6%, Transpose 13.8%, Gelu 6.6% |
| Speaker (CAM++, fp32) | 300 frames, 2, n=15 | 75 | FusedConv + Conv 73.1%; 12 ms is outside the kernels |

## The detector

- 12.66 GMAC per screen. The first dense 3x3 96->96 convolution of each head (heatmap, size, offset) is 3.06 GMAC,
  so the three are 72% of the multiply-adds. They are only 49% of the time: they are the best-optimised work in it.
- GELU costs more than its own 10.9%. ONNX Runtime 1.23's blocked layout (NCHWc) covers Relu, Sigmoid and Tanh only
  (`nchwc_transformer.cc`), so every GELU also forces a reorder out of the layout and back: about 22% in all. A ReLU
  is fused into the convolution before it and costs nothing visible.

Speed of candidate architectures, untrained weights, one interleaved run (4 threads, n=31 rounds, load 67 -> 64):

| Heads / activation / neck | Best ms | Median ms | Median ratio to shipped |
|---|---|---|---|
| dense / GELU / 96 (shipped) | 226 | 405 | 1.00 |
| dense / ReLU / 96 | 160 | 290 | 0.71 |
| one shared depthwise-separable trunk / GELU / 96 | 115 | 207 | 0.58 |
| **shared / ReLU / 96** | 51 | 181 | 0.43 |
| shared / ReLU / 64 | 51 | 154 | 0.35 |

These are speeds only. Whether accuracy survives needs a retrain.

## S1 router: one kernel per attention

`tools/training/fuse_int8_attention.py` rewrites the ~30 loose nodes of each int8 attention into ONNX Runtime's
`QAttention`. Same weights and scales, no retraining: 509 -> 243 nodes, output difference 0.0 on 24 random padded
batches, and identical scores on 2,017 held-out requests (70 everyday, 928 dev, 1,019 test).

| Tokens | Old best / median ms | Fused best / median ms | Median ratio | Rounds |
|---|---|---|---|---|
| 6 | 1.31 / 2.16 | 1.10 / 1.79 | 0.84 | 1159 |
| 12 | 1.95 / 3.00 | 1.66 / 2.81 | 0.93 | 301 |
| 24 | 3.43 / 5.63 | 2.55 / 5.06 | 0.79 | 188 |

2 threads, load 105-124 on 28 CPUs: the direction is reliable, the size is not.

## Tried and dropped: actor-pointer

- The same fusion is 1.20x **slower** on a 30 x 40 batch (4 threads, n=13, load 126-129): `QAttention` cuts the batch
  into 3 x batch x heads small products.
- Scoring elements in length-sorted groups of 8 instead of one padded batch (69% of tokens are real): ratio 0.985 on
  the 84 held-out screens, i.e. nothing. Accuracy 84/84 both ways.
- Nothing in the installed OS calls `actor_pointer.py` today, and `tokenizers` is not in Ubuntu's Python there, so it
  is not a hot path.
