# Obuntu text reader (screen OCR recogniser)

Status: **Experimental**. Reads the words inside a box found by the screen element finder (`screen_det.py`) so a button/label with no accessibility name or OCR phrase still gets a name. Code: `overlay/usr/local/lib/obuntu/computer/screen_ocr.py` (runtime), `tools/training/ocr/` (data, training, eval). Weights are not in git — install via `obuntu-model-fetch vision` from [`model-vision-v2`](https://github.com/obuntu-os/obuntu/releases/tag/model-vision-v2) (`obuntu-ocr-rec-v1.onnx` + `.json`, `3.19 MB` 7-bit QDQ int8 ONNX, `"version": "v2"`, 100% from-scratch training, MIT, zero third-party weights).

## Model
Tiny CRNN + CTC (1.44 M parameters): 1x32xW grayscale -> 4 conv stages -> 2-layer BiGRU -> 120 classes (printable ASCII, GBP/EUR, common typographic marks, a few accented letters). Greedy CTC decode with a mean-character-confidence score; readings under 0.5 are dropped. Exported to static QDQ int8 via `tools/training/optimize_onnx_cpu.py` with **7-bit weights** (`reduce_range=True`, final output head kept in FP32, calibrated on 400 width-stratified train crops at width 256): `3.19 MB`, `1.65 ms/crop` (VNNI) / `2.45 ms/crop` (no-VNNI) on one CPU thread, and **5,226 / 5,226 exact prediction match** between AVX-VNNI and non-VNNI CPUs (eliminating v1's 8-bit AVX2 accumulator overflow drift).

## Data (train splits only; strict decontamination)
- Real (`train-v2-fit`: 222,983 crops across 31,798 screens; plus 5,541 crops across 794 disjoint train screens held out as `dev-v2` for checkpoint selection so `val-clean` is never touched during training):
  - Base text crops from GroundCUA (MIT) and OS-Atlas desktop/linux (Apache-2.0), split **by screenshot** (4 % held out) and teacher-filtered with PP-OCRv5 mobile (Apache-2.0, used only as a label filter within CER 0.25).
  - Mined extra train-only UI crops (`tools/training/ocr/mine_crops.py`) targeting v1's error modes (wide lines, punctuation, paths, multi-word phrases, plus stock Ubuntu GNOME VM train snapshots), decontaminated by both screenshot hash and crop byte hash against `val-clean` and refusing any `.EVAL_ONLY` tree (`0` screen leaks, `0` crop leaks).
- Synthetic (`tools/training/ocr/synth.py`, 35 % of each batch): multi-word UI lines, British English, shortcuts, paths, URLs, timestamps, versions, sizes, GBP prices rendered in Ubuntu / Ubuntu Sans / Ubuntu Mono / Inter / JetBrains Mono / Noto Sans / Liberation / DejaVu / Fira Code / Cantarell / Roboto / Lato at 9–24 px on dark and light themes with LCD subpixel antialiasing, safe crop-margin jitter, blur, and noise.
- Training recipe (`tools/training/ocr/train.py`): warm-started from v1 (`run2/best.pt`), 50 min / 36,157 steps (`bs=256`, cosine LR `4e-4`, `p_real=0.65`, EMA `0.999`, shared-memory near-miss hard-example mining `p_hard=0.20` strictly on train, fork-safe DataLoader workers).

## Held-out results (CPU, one thread, batch 1, never touched during training or checkpoint selection)

| Set | Engine | CER (case-insens.) | CER (case-sens.) | Word acc. (CI) | ms/crop |
|---|---|---:|---:|---:|---:|
| label-checked val (5,226 crops, 1,302 val screens) | **Obuntu OCR v2 (7-bit QDQ, VNNI)** | **0.0171** | **0.0593** | **90.16%** | **1.65** |
| | **Obuntu OCR v2 (7-bit QDQ, no-VNNI)** | **0.0171** | **0.0593** | **90.16%** | **2.45** |
| | Obuntu OCR v2 (FP32, 5.78 MB) | 0.0173 | 0.0593 | 90.09% | 3.33 |
| | Obuntu OCR v1 (8-bit QDQ, VNNI) | 0.0212 | 0.0675 | 88.88% | 1.70 |
| | Obuntu OCR v1 (8-bit QDQ, no-VNNI) | 0.0223 | 0.0695 | 88.44% | 2.49 |
| | PP-OCRv5 mobile (7.8 MB) | 0.130 | 0.211 | 75% | 20–30 |
| all val crops incl. wrong labels (7,434) | **Obuntu OCR v2 (7-bit QDQ)** | **0.243** | **0.2821** | **65.77%** | **1.64** |
| | Obuntu OCR v1 | 0.248 | 0.295 | 64% | 4 |
| | PP-OCRv5 mobile | 0.343 | 0.412 | 53% | 30 |
| | Tesseract 5 (psm 7, 800 crops) | 0.347 | 0.396 | 45% | 190 |

Paired significance vs shipped OCR v1 on the exact 5,226 held-out crops (1,302 screens):
- **VNNI:** `+1.28 pts` word acc (`178` wins / `111` losses, exact McNemar `p = 9.68e-5`, screen-clustered bootstrap 95% CI `[+0.65%, +1.91%]`), `-19.3%` relative CER.
- **No-VNNI (`tools/bench/novnni/novnni.c`):** `+1.72 pts` word acc (`200` wins / `110` losses, exact McNemar `p = 3.60e-7`, screen-clustered 95% CI `[+1.05%, +2.41%]`), `-23.3%` relative CER; **`5,226 / 5,226`** exact prediction match with VNNI (vs `4,921 / 5,226` for v1).
- **Interleaved CPU speed (`tools/bench/onnx_cpu.py bench --hw 32x160 --threads 1`):** `2.99 ms` vs `2.99 ms` (`0.999x`, identical latency).
- **Category gains (VNNI):** `multiword` (`n=1,440`) `82.15% -> 85.14%` (`+2.99 pts`), `punct` (`n=511`) `64.97% -> 69.67%` (`+4.70 pts`), `shortcut` (`n=27`) `55.56% -> 66.67%` (`+11.11 pts`), `numeric` (`n=50`) `98.00% -> 100.00%` (`+2.00 pts`), `word` (`n=3,013`) `96.28% -> 96.32%`.

Caveats: the label-checked set keeps crops where PP-OCR *or* Tesseract agreed with the label; the second block (7,434 crops) is dominated by wrong GroundCUA labels (ceiling ~0.2). arm64 CPU speed is not measured.

## Wiring
`screen_det.to_elements(..., reader=)`: a detection with no OCR words inside, not an icon and shaped like one text line (w/h >= 1.3) is read (at most 40 per screen); the text becomes the element's `name` (so unnamed `text`/`other` boxes are no longer dropped). Off with `OBUNTU_SCREEN_OCR=off`; no model or no onnxruntime = unchanged behaviour. Model lookup: `$OBUNTU_SCREEN_OCR`, `~/.local/share/obuntu/models/screen/`, `/usr/share/obuntu/models/screen/`, `~/obuntu-models/ocr/`.

## Reproduce
```bash
crops.py --boxes boxes-groundcua.jsonl boxes-osatlas.jsonl --split train|val --out DIR
mine_crops.py boxes --boxes boxes-groundcua.jsonl boxes-osatlas.jsonl --split train --need wide,punct,path,multi --deny val-clean --out boxes-raw
filter_crops.py --in boxes-raw --out boxes-clean --model en_rec.onnx --dict en_dict.txt
mine_crops.py merge --base train-clean --extra boxes-clean gnome-clean --deny val-clean --out train-v2
mine_crops.py split --in train-v2 --fit train-v2-fit --dev dev-v2 --dev-frac 0.025 --calib calib-v2.pkl --calib-samples 400 --seed 42 --deny val-clean
flock gpu.lock train.py train --real train-v2-fit --val dev-v2 --init run2/best.pt --out run --minutes 50 --bs 256 --lr 4e-4 --p-real 0.65 --ema 0.999 --p-hard 0.20
train.py export --ckpt run/best.pt --out obuntu-ocr-rec-v2.fp32.onnx
tools/training/optimize_onnx_cpu.py --src obuntu-ocr-rec-v2.fp32.onnx --dst obuntu-ocr-rec-v2.onnx --calib-pkl calib-v2.pkl --samples 400 --calib-width 256
evalrec.py --crops val-clean --engine obuntu --model obuntu-ocr-rec-v2.onnx --items eval-vnni.json
LD_PRELOAD=tools/bench/novnni/novnni.so evalrec.py --crops val-clean --engine obuntu --model obuntu-ocr-rec-v2.onnx --items eval-novnni.json
```
