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

These are speeds only; the trained result follows.

### Trained: ReLU + one shared head

Warm-started and distilled from the shipped model on Kaggle (210 min per variant on a T4, 25,471 screens; every held-out
screen and its near-duplicates removed). The checkpoint and the 0.30 threshold were picked on a separate 332-screen dev
set. Scored once through the OS's own `screen_det.py` (`tools/bench/screen_det_eval.py`); intervals are paired
bootstraps over screens.

| Model | F1, all 1,322 held-out | vs shipped (95%) | Class accuracy |
|---|---|---|---|
| shipped (dense, GELU) | 0.8172 | | 0.742 |
| **n96** (shared, ReLU) | 0.8201 | +0.0029 (-0.0001 to +0.0058) | 0.708 |
| n64 | 0.8172 | +0.0000 (-0.0028 to +0.0028) | 0.704 |
| n96 int8 (48 calibration screens) | 0.8157 | -0.0015 (-0.0043 to +0.0013) | 0.707 |

At the old 0.34 threshold n96 and n64 lose significantly (-0.0061 and -0.0127).

**The held-out set favours the shipped model.** 1,028 of the 1,322 screens have a near-duplicate (256-bit difference
hash within 10 bits) in the shipped model's training data, 335 an identical hash. On the 294 without one:

| Model | F1, 294 clean screens | vs shipped (95%) | Class accuracy |
|---|---|---|---|
| shipped | 0.7628 | | 0.692 |
| n96 | 0.7798 | +0.0170 (+0.0102 to +0.0244) | 0.708 |

So 0.8172 overstates how the shipped detector does on screens it has not seen, and the class-accuracy "loss" is on
screens it had nearly seen in training.

Speed, 1024x576, interleaved, best / median ms (load 38-45 on 28 CPUs). Median per-round ratio of n96 to shipped: 0.28 at
1 thread, 0.31 at 4.

| Threads | shipped | n96 | n96 int8 | Rounds |
|---|---|---|---|---|
| 1 | 500 / 815 | 138 / 195 | 102 / 123 | 16 |
| 2 | 271 / 428 | 82 / 121 | 63 / 87 | 16 |
| 4 | 195 / 354 | 61 / 104 | 65 / 142 | 31 |
| 8 | 135 / 253 | 71 / 168 | 67 / 183 | 31 |

n96 is about 3.2x faster at 4 threads and gains nothing from 8, so its card asks for 4.

### Round 2: trained on the desktop's padding (screen detector 0.2.0)

The desktop pads a screen only to a multiple of 32; round 1 trained padded to a black 1024 square. The same n96
checkpoint scored 1.2 F1 points higher on dev with the black square, so it had learned to use the border.
`TightBatches` / `tight()` train on the desktop's shape. Round 2 carried n96 on for 160 minutes that way. Dev F1 through
the OS code went from 0.8235 to 0.8371. A second residual head layer gave 0.8377 for ~15% more time, so it was dropped.
Threshold (0.30) and variant were picked on dev; held-out results, paired 95% intervals:

| Model | Screens | F1 | vs old detector | Class accuracy | vs old detector |
|---|---|---|---|---|---|
| old (0.1.0) | all 1,322 | 0.8172 | | 0.742 | |
| **new, fp32** | all 1,322 | 0.8316 | +0.0144 (+0.0117 to +0.0171) | 0.712 | -0.030 (-0.038 to -0.022) |
| new, int8, 7-bit weights | all 1,322 | 0.8275 | about +0.010 | 0.711 | |
| old (0.1.0) | 294 with no near-duplicate in its training data | 0.7628 | | 0.692 | |
| **new, fp32** | the same 294 | 0.7919 | +0.0292 (+0.0228 to +0.0360) | 0.716 | +0.023 (+0.007 to +0.039) |

Class accuracy falls only on the screens the old model had nearly seen in training; on the others it rises.

Quiet laptop (load 9-19 on 28 CPUs, 10-60% busy), interleaved, best / median ms and median ratio to old, n=15-27:

| Threads | old | new fp32 | new int8 (7-bit) |
|---|---|---|---|
| 1 | 364 / 405 | 108 / 121 (0.29) | 74 / 80 (0.20) |
| 2 | 268 / 296 | 79 / 94 (0.32) | 55 / 64 (0.21) |
| 4 | 178 / 204 | 48 / 73 (0.31) | 36 / 46 (0.22) |
| 8 | 161 / 256 | 62 / 97 (0.43) | 60 / 117 (0.43) |

OpenVINO took 3.1x ONNX Runtime's time on both old and new, LiteRT 1.42x on the old (4 threads, n=12-29, load 16).
The whole `detect_image` call: 266 -> 206 ms (ratio 0.78, 88 held-out screens).

## int8 can break silently on CPUs without VNNI

ONNX Runtime's AVX2 int8 kernels add pairs of products in 16 bits. With 8-bit weights that overflows on CPUs without
VNNI (most laptops before about 2019-2021), with no error. `tools/bench/novnni/novnni.c` hides VNNI from a program at
native speed; its output was identical to QEMU's Haswell for the detector.

| Model | With VNNI | Without |
|---|---|---|
| New detector, 8-bit weights (40 dev screens, F1) | 0.828 | **0.634** |
| New detector, 7-bit weights (same) | 0.826 | 0.826 |
| Shipped OCR, 8-bit weights (5,226 crops, word accuracy) | 0.8888 | 0.8844 |
| OCR, 7-bit weights (same) | 0.8873 | 0.8873 |
| Shipped S1 (300 requests) | 293 routes, 237/258 actions right | the same |

`optimize_onnx_cpu.py` now always uses 7-bit weights. **fp32 is the detector to ship:** without VNNI, int8 takes 0.80-0.96
of fp32's time (n=15-17), which does not pay for 0.4 F1 points. Where VNNI exists it is a third faster. arm64 was not measured.

## int8 detector: why the two earlier results disagreed

In the old int8 model only 31% of the time is `QLinearConv`. The rest is GELU, taken apart into Erf, Div and Mul with
quantise and dequantise steps around them (Erf 23%, DequantizeLinear 17%, QuantizeLinear 10%). What it wins in the
convolutions it loses there, so the result swings with machine load. With ReLU the int8 model is 72% convolution and
wins clearly on 1-2 threads (4.9x shipped at 1), but not at 4 or more.

## Other runtimes: keep ONNX Runtime

Interleaved, Ubuntu's ONNX Runtime 1.23.2 against OpenVINO 2026.5.1 and LiteRT 2.5.0, load 21-27 on 28 CPUs (36-86%
busy: calmer than the earlier runs, still not idle). Ratios are medians per round; below 1 beats ONNX Runtime.

| Model, threads | ONNX Runtime best / median ms | OpenVINO | LiteRT | Rounds |
|---|---|---|---|---|
| Shipped detector, 4 | 151 / 227 | 2.27x | 1.35x | 16 |
| n96 detector, 4 | 46 / 57 | 2.65x | | 44 |
| n96 int8, 4 | 29 / 45 (0.77x n96 fp32) | 1.39x n96 fp32 | | 44 |
| S1 (int8), 2 | 1.75 / 2.47 | 9.3x | | 241 |
| OCR (int8), 1 | 2.96 / 3.19 | 0.91x | | 900 |
| Speaker (fp32), 2 | 35 / 49 | 0.82x, **wrong output** | | 95 |

OpenVINO's speaker embedding has cosine 0.10 with ONNX Runtime's for the same speech-like input, at f32 precision too,
so its time there does not count. The only real win is 9% on a 3 ms text crop, which does not pay for a new dependency.

S1 fusion repeated at load 21-24: 0.84 at 6 and 12 tokens, 0.92 at 16, 0.84 and 0.84 at 24 (n=1069-1513). One shorter run
at 24 tokens gave 1.31 (n=412) and did not repeat.

## Reading a whole screen

Median ms per part with the n96 detector, 200 full-HD held-out screens, load 31-37: detector 75, reading text in the
boxes on 4 threads 45 (one by one: about twice that), PNG decode 32, resize and normalise 28, peaks and NMS 4. The whole
`detect_image` call: 219 -> 166 ms against the shipped detector on the same code (n=180, ratio 0.78).

No custom kernel was written. With ReLU, 89% of the detector is convolution that ONNX Runtime already runs in its blocked
AVX2 layout, and nothing else in it is above 4%.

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

The numbers above are for the from-scratch S1, which is not published. The public S1 v3 (MiniLM) keeps Q, K and V as three
layers, so the tool now also joins those, with one weight scale per column: 874 -> 282 nodes. All scores were exactly equal
on 9,317 requests through `obuntu-s1` (3,735 held-out and dev, the rest from training text), and equal again with VNNI
hidden. Released as `model-s1-v3.1`. 2 threads, load 10-11 on 28 CPUs, n=2,000 each:

| Tokens | v3 best / median ms | v3.1 best / median ms | Ratio |
|---|---|---|---|
| 6 | 0.86 / 1.05 | 0.66 / 0.80 | 0.76 |
| 12 | 1.31 / 1.51 | 0.98 / 1.13 | 0.75 |
| 12, repeated | 1.15 / 1.29 | 0.90 / 1.00 | 0.78 |
| 24 | 1.91 / 2.06 | 1.48 / 1.62 | 0.78 |

The from-scratch S1 was not released in its place. On the same rows it routes slightly worse than v3 (CLINC150 0.909 vs
0.923, HWU64 0.911 vs 0.930, SLURP 0.892 vs 0.900) and answers fewer commands alone, though fewer of those are wrong
(the four public sets, everyday phrases and the Obuntu test together: 52 wrong actions vs 64).

## Tried and dropped: actor-pointer

- The same fusion is 1.20x **slower** on a 30 x 40 batch (4 threads, n=13, load 126-129): `QAttention` cuts the batch
  into 3 x batch x heads small products.
- Scoring elements in length-sorted groups of 8 instead of one padded batch (69% of tokens are real): ratio 0.985 on
  the 84 held-out screens, i.e. nothing. Accuracy 84/84 both ways.
- Nothing in the installed OS calls `actor_pointer.py` today, and `tokenizers` is not in Ubuntu's Python there, so it
  is not a hot path.

## Ultra-low-bit LLM CPU AVX-VNNI throughput (`llama.cpp`)

Measured on `Qwen3-0.6B` (751.6M params, `llama.cpp-engram` `c053e54`, `llama-bench -ngl 0 -p 128 -n 64 -r 3`,
i7-13850HX AVX2 + AVX-VNNI, 2026-12-24; throughput-only, PTQ ternary requires QAT for accuracy):

| Quant | Size | 4t `pp128` (t/s) | 4t `tg64` (t/s) | 8t `pp128` (t/s) | 8t `tg64` (t/s) |
|---|---:|---:|---:|---:|---:|
| `Q8_0` | 762 MiB | 130.9 ± 21.5 | 32.2 ± 12.8 | 210.5 ± 18.3 | 55.0 ± 2.0 |
| `Q4_K_M` | 456 MiB | 131.7 ± 17.6 | 38.0 ± 5.7 | 469.8 ± 116.6 | 69.5 ± 5.5 |
| `IQ4_XS` (4.25 bpw) | 424 MiB | 318.2 ± 67.3 | **77.4 ± 1.5** | 413.3 ± 12.4 | 64.9 ± 1.4 |
| `IQ3_XS` (3.3 bpw) | 356 MiB | 387.0 ± 16.9 | 40.7 ± 3.9 | 424.7 ± 14.7 | 46.4 ± 2.2 |
| `IQ2_XXS` (2.06 bpw) | 262 MiB | 368.4 ± 28.4 | 62.5 ± 7.8 | 462.9 ± 32.9 | 66.5 ± 1.4 |
| **`TQ2_0` (2.06 bpw ternary)** | **314 MiB** | **456.8 ± 2.7** | **106.4 ± 5.4** | **664.9 ± 72.5** | **86.7 ± 2.0** |
| `TQ1_0` (1.69 bpw ternary) | 294 MiB | 206.6 ± 3.3 | 90.4 ± 1.6 | 286.8 ± 17.7 | 76.1 ± 3.6 |

- **Target `TQ2_0` (not `TQ1_0`) for ternary / BitNet b1.58 QAT on CPU:** `2.2×` faster prefill and `+18%` faster decode
  than `TQ1_0` for only `+20 MiB`.
- **Avoid `IQ3_XS` on CPU:** decode drops to `40.7 / 46.4 t/s` — slower than `IQ4_XS`, `Q4_K_M`, and `Q8_0` at 8 threads.
