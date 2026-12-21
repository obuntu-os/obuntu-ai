# Obuntu text reader (screen OCR recogniser)

Status: **Experimental**. Reads the words inside a box found by the screen element finder (`screen_det.py`) so a button/label with no accessibility name or OCR phrase still gets a name. Code: `overlay/usr/local/lib/obuntu/computer/screen_ocr.py` (runtime), `tools/training/ocr/` (data, training, eval). Weights are not in git (release asset `obuntu-ocr-rec-v1.onnx` + `.json`, ~5.8 MB, own from-scratch training, no third-party weights).

## Model
Tiny CRNN + CTC (1.44 M parameters): 1x32xW grayscale -> 4 conv stages -> 2-layer BiGRU -> 120 classes (printable ASCII, GBP/EUR, common typographic marks, a few accented letters). Greedy CTC decode with a mean-character-confidence score; readings under 0.5 are dropped. fp32 ONNX (int8 not needed: ~4 ms/crop on one CPU thread).

## Data (datasets first)
- Real: text crops from the text-labelled boxes of GroundCUA (MIT) and OS-Atlas desktop/linux (Apache-2.0), ~243k crops, split **by screenshot** (same path hash as the detector, 4 % held out). About 30 % of GroundCUA "text" labels are an icon's description ('close', 'horizontal scroll bar'), not the visible text, so a permissive teacher (PP-OCRv5 mobile, Apache-2.0, used only as a label filter) must read the label within CER 0.25: 160k crops kept. The Obuntu VM grounding capture is EVAL_ONLY and never used.
- Synthetic (fills the gap): UI strings, British English (colour, organise, licence...), shortcuts, paths, versions, sizes, times, GBP prices rendered in Ubuntu/Inter/Liberation/Noto/JetBrains Mono/Fira Code at 9-24 px on light and dark backgrounds with blur/noise. 45 % of each batch.

## Held-out results (CPU, one thread, batch 1)
| set | engine | CER (case-insens.) | CER (case-sens.) | word acc. | ms/crop |
|---|---|---|---|---|---|
| label-checked val (5,226 crops, 1,302 val screens) | **Obuntu v1** | **0.022** | **0.075** | **88 %** | **4** |
| | PP-OCRv5 mobile (7.8 MB) | 0.130 | 0.211 | 75 % | 20-30 |
| all val crops incl. wrong labels (7,434) | **Obuntu v1** | **0.248** | 0.295 | 64 % | 4 |
| | PP-OCRv5 mobile | 0.343 | 0.412 | 53 % | 30 |
| | Tesseract 5 (psm 7, 800 crops) | 0.347 | 0.396 | 45 % | 190 |

Caveats: the label-checked set is chosen where PP-OCR *or* Tesseract agree with the label, so it favours them, yet v1 still wins; but v1 also learned GroundCUA's labelling conventions, which part of the gap is. The second block is dominated by wrong labels (ceiling ~0.2). Nothing here is measured on real Obuntu screens yet.

## Wiring
`screen_det.to_elements(..., reader=)`: a detection with no OCR words inside, not an icon and shaped like one text line (w/h >= 1.3) is read (at most 40 per screen); the text becomes the element's `name` (so unnamed `text`/`other` boxes are no longer dropped). Off with `OBUNTU_SCREEN_OCR=off`; no model or no onnxruntime = unchanged behaviour. Model lookup: `$OBUNTU_SCREEN_OCR`, `~/.local/share/obuntu/models/screen/`, `/usr/share/obuntu/models/screen/`, `~/obuntu-models/ocr/`.

## Reproduce
```
crops.py --boxes boxes-groundcua.jsonl boxes-osatlas.jsonl --split train|val --out DIR
filter_crops.py --in train-raw --out train-clean --model en_rec.onnx --dict en_dict.txt
flock gpu.lock train.py train --real train-clean --val val-clean --out run1 --minutes 30   # ~7.6k steps, bs 256
train.py export --ckpt run1/best.pt --out obuntu-ocr-rec-v1.onnx
evalrec.py --crops val-clean --engine obuntu --model obuntu-ocr-rec-v1.onnx
```
Next: measure on real Obuntu screens (VM capture, eval only), add the Obuntu themes/fonts the VM uses to the synthetic set, line-level (multi-word, wider) crops, then ship as a release asset.
