# Obuntu Open-Weight Models

All Obuntu models are trained on openly licensed public datasets and synthetic Obuntu Gym trajectories, with every evaluation benchmark excluded from training. They use industry-standard formats: **GGUF** for LLMs/VLMs, **ONNX** for fast CPU routing/perception, **CTranslate2** for speech-to-text.

## What you can download today (27 December 2026)

| Model | How |
|---|---|
| Obuntu S1 v4 (command router, `all-MiniLM-L6-v2` + synthetic traps/paraphrases + ensemble KD + exact RLVR, fused `QAttention` int8, 23.1 MB) | `obuntu-model-fetch s1`, from the [`model-s1-v4`](https://github.com/obuntu-os/obuntu/releases/tag/model-s1-v4) release (`91.16%` 6-set macro, `44.2%` `intent-kinds` with `0` `open_app` misuse, `4.2×` fewer voice-trap misfires; see [obuntu-s1.md](obuntu-s1.md)) |
| Obuntu Screen Vision v2 (Screen Det 0.2.0 + OCR v2 7-bit QDQ) | `obuntu-model-fetch vision`, from the [`model-vision-v2`](https://github.com/obuntu-os/obuntu/releases/tag/model-vision-v2) release |
| Obuntu Verifier v2 (post-action step & goal verifier) | `obuntu-model-fetch verifier`, from the [`model-verifier-v2`](https://github.com/obuntu-os/obuntu/releases/tag/model-verifier-v2) release |
| Obuntu Actor Pro 4B, GRPO v7 (2.6 GB with its vision projector) | [`obuntu-os/obuntu-actor-pro-4b-GGUF`](https://huggingface.co/obuntu-os/obuntu-actor-pro-4b-GGUF) on Hugging Face; `obuntu-model-fetch pilot` once [obuntu#380](https://github.com/obuntu-os/obuntu/pull/380) is released |

**`obuntu-model-fetch` does not download the other models below yet.** Some are on [Hugging Face](https://huggingface.co/obuntu-os), possibly as a different build. The `obuntu-model-*` APT packages are not published. The catalog describes the current builds and their measured results; the from-scratch S1 in it is a newer build than the one you can download, and is not a clear improvement on it (see [cpu-speed.md](cpu-speed.md)). The plan is open weights: release assets on GitHub (each under 2.0 GiB), Hugging Face and signed packages on `obuntu.dev`. Model weights are never committed to git.

## Model catalog (current builds)

| Model | APT Package | Format | `.deb` Size | Runtime Artifact | Origin | Purpose | Licence |
|---|---|---|---|---|---|---|---|
| **Obuntu S1** | `obuntu-model-s1` | ONNX (`int8`) | 12 MB | 17.5 MB (`s1.int8.onnx`) | 100% from scratch (`obuntu-enc` Soup) | Sub-millisecond (`0.85 ms` CPU) voice/command route & intent classifier | MIT |
| **Obuntu Actor Pointer** | `obuntu-model-actor-pointer` | ONNX (`int8`) | 12 MB | 17.2 MB (`obuntu-actor-pointer.int8.onnx`) | 100% from scratch (`obuntu-enc`) | Fast (`23.7 ms` CPU) AT-SPI2 / DOM UI element selector (`100.0%` on unseen apps) | MIT |
| **Obuntu OCR** | `obuntu-model-ocr` | ONNX (`7-bit QDQ int8`) | 2.8 MB | 3.19 MB (`obuntu-ocr-rec.onnx`) | 100% from scratch (CRNN+CTC) | Screen text recogniser v2 (`1.65 ms/crop` CPU, `90.16%` word acc, `1.71%` CER, 100% VNNI/no-VNNI parity) | MIT |
| **Obuntu Screen Det** | `obuntu-model-screen-det` | ONNX (`fp32`) | 5.5 MB | 6.0 MB (`obuntu-screen-det.onnx`) | 100% from scratch (CenterNet) | UI element bounding-box detector (`0.8316` F1 across 1,322 held-out screens; 3.2x faster on the CPU than 0.1.0, see [cpu-speed.md](cpu-speed.md)) | MIT |
| **Obuntu Verifier** | `obuntu-model-verifier` | JSON weights | 3.5 KB | 4.6 KB (`obuntu-verifier.json`) | 100% from scratch | Post-action step-worked & goal-done verifier (`0.9557` goal / `0.9387` step AUC, `98.0%` neg. precision, `< 1 ms` CPU) | MIT |
| **Obuntu STT EN** | `obuntu-model-stt-en` | CTranslate2 (`int8`) | 127 MB | 161 MiB (`model.bin`) | `distil-whisper/distil-small.en` LoRA | Modular English speech-to-text specialist (`3.9–4.1×` realtime on CPU, `faster-whisper`) | MIT |
| **Obuntu Actor Lite** | `obuntu-model-actor-lite` | GGUF (`Q4_K_M`) | 326 MB | 333 MiB (English-pruned) | `Qwen3-0.6B` LoRA | Ultra-lightweight pure-CPU text-element & desktop action actor (`1.30 s/step` CPU) | Apache-2.0 |
| **Obuntu S2** | `obuntu-model-s2` | GGUF (`Q4_K_M`) | 1.0 GiB | 1.02 GiB (English-pruned) | `Qwen3.5-2B` LoRA | Multi-step desktop task planner & safety gate (`98.75%` `ask_ok` on 400 real tasks) | Apache-2.0 |
| **Obuntu Actor** | `obuntu-model-actor` + `obuntu-model-actor-vision` | GGUF (`Q5_K_M` + `mmproj q8_0`) | 1.1 GiB + 399 MB | 1.08 GiB + 425 MiB (English-pruned) | `mPLUG/GUI-Owl-1.5-2B` LoRA | Compact 2B multimodal visual desktop actor & UI grounder | Apache-2.0 |
| **Obuntu Actor Pro** | `obuntu-model-actor-pro` + `obuntu-model-actor-pro-vision` | GGUF (`IQ4_XS` + `mmproj q8_0`) | about 2.0 GiB + 407 MB | 2.02 GiB + 433 MiB (English-pruned) | `mPLUG/GUI-Owl-1.5-4B-Instruct` QLoRA + GRPO v7 | Flagship 4B multimodal actor with 3-stage `GroundCascade` (beats 235B on ScreenSpot-Pro) | MIT |

## Industry Benchmark Scorecard (Strictly `.EVAL_ONLY`)

No benchmark file is used for training, tuning, or vocabulary pruning. Some public training sets do contain
near-identical screens, however. Compared by 256-bit difference hash with Actor Pro's 2,683 real SFT training screens
(GroundCUA, OS-Atlas, Jedi; checked 2026-12-22, GRPO's extra Jedi rows not included):

| Benchmark | Items on a closely matching screen (≤ 4 bits) | Looser match (≤ 10 bits, includes look-alikes) |
|---|---:|---:|
| ScreenSpot-Pro (`n=1,581`) | 0 | 2 |
| OSWorld-G (`n=510`) | 3 (0.6%) | 6 (1.2%) |
| UI-Vision (`n=900`) | 20 (2.2%) | 51 (5.7%) |

Leaving those items out does not move OSWorld-G (68.82% → 68.84% in the paired rerun). The effect on UI-Vision has not
been measured yet, so read that score with this in mind. New training rows drop such screens
(`tools/datasets/groundcua_it.py`).

### Visual Computer-Use Grounding (4,263 Unseen Screens, 0 Unparsed)

Evaluated via `tools/training/actor/bench_industry.py` using Obuntu's 3-stage `GroundCascade` (`--crop-zoom 1024 --cascade-tight 512`, `--image-min-tokens 1024`). The 4B column is GRPO v7 (2026-12-26):

| Benchmark | Split / Focus | Obuntu Actor 2B (`Q5_K_M`, 2-stage zoom) | Obuntu Actor Pro 4B (`IQ4_XS`, 3-stage cascade) | Reference Frontier Baseline |
|---|---|---:|---:|---|
| **ScreenSpot-Pro** (`n=1,581`) | 4K pro desktop apps overall | 54.52% | **65.15%** (`1,030/1,581`) | Qwen3-VL-235B-A22B Instruct: 62.0% (**beaten at 59× smaller size**) |
| — Office (`n=230`) | Spreadsheets, docs, slides | 70.87% | **82.17%** | — |
| — Scientific (`n=254`) | MATLAB, RStudio, Jupyter | 58.27% | **66.14%** | — |
| — Dev (`n=299`) | IDEs, terminals, Git GUIs | 57.86% | **65.22%** | — |
| — OS (`n=196`) | Desktop shells & settings | 47.96% | **61.73%** | — |
| — Creative (`n=341`) | Blender, GIMP, Premiere | 47.80% | **60.12%** | — |
| — CAD (`n=261`) | AutoCAD, SolidWorks, KiCad | 46.36% | **58.24%** | — |
| **OSWorld-G** (`n=510`) | Real Ubuntu Linux desktop | 57.06% | **71.37%** (`364/510`) | Qwen3-VL-235B-A22B: 68.3% (published score, different harness, no cascade) |
| **ScreenSpot-v2** (`n=1,272`) | Overall (Desktop / Mobile / Web) | 88.29% | **93.24%** (`1,186/1,272`) | — |
| — Desktop (`n=334`) | Text `98.45%` (`191/194`), Icon `92.86%` (`130/140`) | 92.22% | **96.11%** | — |
| **UI-Vision** (`n=900`) | Basic `43.67%` · Functional `41.33%` · Spatial `22.67%` | 21.89% | **35.89%** | — |

Distilling Actor Pro 4B into the 2B actor gains 2.5 to 10 points on four of these suites, but no candidate has passed the
Pilot guards yet, so the shipped 2B is unchanged: [actor-2b-distillation.md](actor-2b-distillation.md).

### Specialist, Structured, Routing & Speech Benchmarks

| Model | Strictly Held-Out Evaluation Suite | Verified Result | Latency / Footprint |
|---|---|---|---|
| **Obuntu Actor Pointer** | 6 unseen Linux apps (`GroundCUA` held-out, `n=684`) | **100.0% (`684/684`)** | `23.7 ms` pure CPU · `17.2 MB` ONNX int8 |
| **Obuntu Actor Lite** | `public-elements` / `gym-steps` / `type_acc` | **100.0%** / **71.64%** / **93.53%** | `1.30 s/step` pure CPU · `333 MiB` GGUF |
| **Obuntu S1** | 7-set macro (Obuntu + SLURP + MASSIVE + HWU64 + CLINC150 + Snips + OOS) | **90.82% macro** (`5×` fewer unsafe misroutes vs MiniLM) | `0.85 ms` pure CPU · `17.5 MB` ONNX int8 |
| **Obuntu S2** | 400 real held-out multi-step tasks + safety gate | **98.75% `ask_ok`** · **96% `hand_pass`** | `1.02 GiB` GGUF (`Q4_K_M`) |
| **Obuntu OCR** | 5,226 held-out UI crops (7-bit Static QDQ INT8, VNNI & no-VNNI) | **90.16% word acc** · **1.71% CER** (`+1.28 pts` VNNI / `+1.72 pts` no-VNNI, `5,226/5,226` parity) | `1.65 ms/crop` pure CPU · `3.19 MB` ONNX |
| **Obuntu Screen Det** | 1,322 held-out desktop screens | **0.8316 F1** | `6.0 MB` ONNX (`fp32`) |
| **Obuntu Verifier** | Held-out Obuntu Gym step/goal deltas | **0.9557 goal / 0.9387 step AUC** (`98.0%` negative precision, 3 vs 6 false alarms) | `< 1 ms` pure CPU · `4.6 KB` JSON |
| **Obuntu STT EN** | Artificial Analysis `AA-WER` (`n=80` each) | LibriSpeech clean **4.66%** (`3.9× RT`), other **8.21%**, Earnings-22 **18.82%** | `161 MiB` MIT CTranslate2 int8 (3.98× smaller than 641 MB AGPL baseline) |
| **Obuntu STT EN → Local 4B** | Artificial Analysis `Big Bench Audio` (`n=200`, 0 unparsed) | **69.00% overall** (`navigate 78%`, `web_of_lies 72%`, `object_counting 70%`, `formal_fallacies 56%`) | 100% offline (`4.09× RT` CPU STT + local CUDA0 JSON-constrained 4B) |

## Specialist mode

[specialist-mode.md](specialist-mode.md): local Lite-first specialist mode. Talk, plan, chat and
code stay on Actor Lite. No cloud route and no token cost. Larger local models are teachers.
Optional local vision and Neon stay off until opted in.

## Unified Specialist Router & Hardware Tiers

Use `tools/router/obuntu_router.py` as the single entrypoint across every Obuntu specialist. It probes local VRAM, RAM, CPU cores, and SIMD capabilities (`avx_vnni`, `avx2`, `neon`), chooses the right hardware tier, and emits tuned engine/kernel flags:

| Tier | Target Hardware | Active Stack | Total Disk / RAM Footprint |
|---|---|---|---|
| **`ultra_low`** | Low-end CPU-only devices (< 8 GB RAM, no GPU) | `obuntu-s1` + `obuntu-actor-pointer` + `obuntu-actor-lite` + `obuntu-ocr` + `obuntu-screen-det` + `obuntu-verifier` + `obuntu-stt-en` | **~540 MB total** (100% CPU, AVX-VNNI / AVX2 / NEON) |
| **`cpu_standard`** | Standard laptops (8–16 GB RAM, CPU / iGPU) | `ultra_low` stack + `obuntu-s2` planner + `obuntu-actor` (2B visual) | ~2.7 GiB total |
| **`gpu_pro`** | Laptops/desktops with >= 6 GB VRAM | Full stack + **Obuntu Actor Pro 4B (`IQ4_XS`)** + 3-stage `GroundCascade` (`--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --image-min-tokens 1024`) | **~3.4 GiB VRAM** active (`56 tok/s` decode, `589 tok/s` prefill on RTX 2000 Ada) |

```bash
# Probe local hardware and resolve optimal specialist + tuned kernel flags
python3 tools/router/obuntu_router.py --route computer_use --vision --screen-width 3840
python3 tools/router/obuntu_router.py --route computer_use --structured --pointer-conf 0.92
python3 tools/router/obuntu_router.py --audio
```

## Installing via APT (Obuntu)

These packages are not in the repository yet. Once they are published, this is how to install them:

```bash
sudo apt update

# Flagship GPU Pro desktop stack
sudo apt install obuntu-model-s1 obuntu-model-s2 obuntu-model-actor-pro \
  obuntu-model-actor-pointer obuntu-model-ocr obuntu-model-screen-det \
  obuntu-model-verifier obuntu-model-stt-en

# Ultra-low pure-CPU stack (~540 MB total)
sudo apt install obuntu-model-s1 obuntu-model-actor-pointer obuntu-model-actor-lite \
  obuntu-model-ocr obuntu-model-screen-det obuntu-model-verifier obuntu-model-stt-en
```

## Using with Standard Industry Harnesses

### llama.cpp (`llama-server`)

```bash
# Flagship 4B Pro Computer-Use Actor (CUDA FlashAttention + q8_0 KV cache)
llama-server \
  -m /usr/share/obuntu/models/actor-pro/obuntu-actor-pro-IQ4_XS.gguf \
  --mmproj /usr/share/obuntu/models/actor-pro/obuntu-actor-pro-mmproj-q8_0.gguf \
  --host 127.0.0.1 --port 8080 --n-gpu-layers 99 --parallel 1 \
  --image-min-tokens 1024 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --ctx-size 4096 --jinja

# Planner (S2) or Ultra-Low CPU Actor Lite
llama-server -m /usr/share/obuntu/models/s2/obuntu-s2-Q4_K_M.gguf --host 127.0.0.1 --port 8081 -c 4096 --jinja
llama-server -m /usr/share/obuntu/models/actor-lite/obuntu-actor-lite-Q4_K_M.gguf --host 127.0.0.1 --port 8082 -c 4096 --jinja
```

### Ollama

```bash
ollama create obuntu-actor-pro -f /usr/share/obuntu/models/actor-pro/Modelfile
ollama create obuntu-actor -f /usr/share/obuntu/models/actor/Modelfile
ollama create obuntu-actor-lite -f /usr/share/obuntu/models/actor-lite/Modelfile
ollama create obuntu-s2 -f /usr/share/obuntu/models/s2/Modelfile
```

### faster-whisper (CTranslate2 `int8`)

```python
from faster_whisper import WhisperModel

model = WhisperModel("/usr/share/obuntu/models/stt-en", device="cpu", compute_type="int8")
segments, info = model.transcribe("command.wav", language="en", beam_size=1)
```

## Building Packages & Release Assets Locally

```bash
scripts/package-models.sh --version 0.1.0 --models-dir ~/obuntu-models --out ~/obuntu-models/dist
```

Every built `.deb` includes `/usr/share/doc/<package>/copyright`, `LICENSE*.txt`, and `ATTRIBUTION*.txt` documenting upstream licences, Apache-2.0 Section 4 modification notices, and public dataset attributions.

## Intent Kinds (setting vs app vs in-app action)

[`intent-kinds.md`](intent-kinds.md): a dataset and a held-out eval for the request kinds the models confused (a setting or an action inside an open app answered with `open_app`), baseline numbers for the shipped S1 / S2 / Actor-lite, and the opt-in flags that add the train split to each training mix.

[`prompt-optimisation.md`](prompt-optimisation.md): automated prompt search for Actor-lite on the intent-kinds task (`tools/bench/prompt_opt.py`), selected on a train-split dev sample and checked once on the held-out split through `promotion_gate.py`. Result after two rounds (the second constrained): +3.4 / +3.75 points of kind accuracy but -2.4 / -1.6 points of set-capability accuracy, so the shipped prompt stays.

## Actor Pro A/B results

[`inferd.md`](inferd.md): obuntu-inferd against llama-server, the click-prompt findings and the settings that failed (2026-12-24).

[`actor-pro-ab.md`](actor-pro-ab.md): every Actor Pro candidate (imatrix, GRPO v2 to v7, a plain 8B) paired against the shipped model. GRPO v7 is the first to pass the gate and is the shipped Actor Pro since 2026-12-27.

## Efficiency & Training Roadmap

[`efficiency-roadmap.md`](efficiency-roadmap.md) maps published pretraining, distillation, quantisation and RL research onto each model and training script, with a ranked one-PR-per-item backlog, a per-script training-efficiency audit (activations, optimizer states, precision, kernels, data pipeline), how to train and run bigger models on an 8 GB GPU + 62 GB RAM machine, and a "don't bother" list.

[`long-context-recall.md`](long-context-recall.md) tests the "4M tokens in a 7 MB cache" claim: the memory figure reproduces, recall does not without text lookup.

[`systems-roadmap.md`](systems-roadmap.md) goes one level deeper on training systems: per-arch kernel support (SDPA/FlashAttention/Triton/Liger/FP8 on sm_89 vs T4/P100), memory algorithms (block-wise BAdam/LISA, CPU/NVMe offload, QLoRA weight streaming), host-device data movement, a code audit of hidden syncs, the max trainable model size on this laptop and on Kaggle 2xT4, and 15 benchmarked implementation tasks (D0–D14).

[`glm54-and-complementary-learning.md`](glm54-and-complementary-learning.md): what GLM-5.4 (loop transformer, cross-stage distillation) and complementary learning systems (a fast episodic memory beside a slow, interleaved learner) offer the small models, with seven ranked experiments for the threads that own each area. Nothing in it was trained or measured.

[`offload-full-ft.md`](offload-full-ft.md) describes `tools/training/offload_ft.py`: full fine-tuning of models larger than the GPU (measured up to Qwen3-8B on the 8 GB laptop GPU) by training one block of weights at a time and streaming the frozen layers from pinned RAM.

## Licences & Dataset Attributions

- **100% From-Scratch MIT Models (`obuntu-s1`, `obuntu-actor-pointer`, `obuntu-ocr`, `obuntu-screen-det`, `obuntu-verifier`):** Trained from random initialisation with zero third-party model weights. Pretraining corpora: `HuggingFaceFW/fineweb-edu` (ODC-By 1.0), GOV.UK Content API (UK OGL v3.0), UK Parliament Hansard (Open Parliament Licence v3.0). Fine-tuning datasets (train splits only): Obuntu synthetic/Gym (MIT), `ServiceNow/GroundCUA` (MIT), `OS-Atlas` Linux subset (Apache-2.0), `SLURP` / `MASSIVE` / `HWU64` (CC-BY-4.0), `CLINC150` (CC-BY-3.0), `Snips` (CC0-1.0).
- **MIT Derived Models (`obuntu-actor-pro`, `obuntu-stt-en`):** Derived respectively from `mPLUG/GUI-Owl-1.5-4B-Instruct` (MIT) + `xlangai/Jedi` (Apache-2.0) / `GroundCUA` (MIT) / `OS-Atlas` (Apache-2.0) / Obuntu synthetic spatial crops and GNOME VM instructions, reworded with Qwen3.5-4B (MIT), and `distil-whisper/distil-small.en` (MIT) + `OpenSLR LibriSpeech` / `PolyAI MInDS-14` (CC-BY-4.0).
- **Apache-2.0 Derived Models (`obuntu-s2`, `obuntu-actor`, `obuntu-actor-lite`):** Derived from `Qwen/Qwen3.5-2B`, `mPLUG/GUI-Owl-1.5-2B`, and `Qwen/Qwen3-0.6B` (all Apache-2.0), with full Apache-2.0 Section 4 modification notices bundled inside each package.
