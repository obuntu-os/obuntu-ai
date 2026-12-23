# Obuntu models: pretraining and efficiency research mapped to our scripts

Date: 2026-12-20. Scope: read-only review of this repo at `558c844` plus local run logs under `~/obuntu-models/`. Nothing was trained or launched for this review.

Goal (updated by the user): **don't lose accuracy, and be able to build BIGGER models on the same compute and this same machine.** So:

- any compression must be accuracy-preserving, with the before/after delta measured;
- a dedicated section (§3) covers how to train and run larger-capacity models on this exact box: RTX 2000 Ada Laptop **8 GB** (nvidia-smi: 8188 MiB), **62 GiB RAM**, 28 CPU threads, NVMe, plus Kaggle T4x2 / P100 sessions.

How to read the evidence:

- **Citations** were checked against arXiv or the primary page. Anything that was not checked is marked *not verified*.
- **GPU-hour figures** are my estimates. They are calibrated from one measured number: `obuntu-enc` v2 MLM pretraining runs at **~21,000 tok/s** on the laptop GPU (25M params, seq 128, `~/obuntu-models/scratch-v2/enc/log.jsonl`, 4.3 GB peak). For larger models I assume about **6 TFLOP/s effective** on the laptop and about **30 TFLOP/s effective** on Kaggle T4x2 with DDP and fp16. Re-calibrate from the first 300 steps of any run; `pretrain_mlm.py --budget_hours` already does this.
- **No benchmark numbers are invented.** Expected effects are stated as directions with the evidence they come from.

---

## 0. Findings from the code and logs that change the priorities

1. **The from-scratch STT does not learn.** The last Kaggle run, `~/obuntu-models/kaggle/out-stt-v3/obuntu-stt-scratch/metrics.json`, was written after commit #48 and has vocab 1024 and subsampling 4.
   - It reports `best_clean_wer: 1.0`, `final_other_wer: 1.0` and `final_en_gb_wer: 1.0`.
   - Per the log, the loss sits at ~6.3 from epoch 2 to epoch 24. ln(1024) = 6.93, so the output is close to uniform.
   - This is a training-dynamics or pipeline bug, not something a research technique fixes. It needs debugging before anything in §1.7 matters.
   - *Update:* the STT fix branch (`fix/stt-scratch-efficiency`) switches T4 from emulated bf16 to fp16 + GradScaler, a likely root cause, and adds a local overfit check before the next Kaggle run.
   - **The same `torch.cuda.is_bf16_supported()` pattern is in 7 other trainers that run on Kaggle T4** (§6, fix A1).
2. **The S2 from-scratch planner is trained on ~50x too few tokens.**
   - Pretraining is 3,500 steps × bs 32 × 512 tokens ≈ **57M tokens** for a **135M** model, from a corpus capped at **30M tokens** (`tools/kaggle/s2_scratch_train.py:48-53,152,190`).
   - That is ~0.4 tokens/param. Chinchilla-optimal is ~20 (2203.15556), and small deployed models are over-trained far past that (SmolLM2 2502.02737; Sardana 2401.00448).
   - No result from this run was found locally (only `obuntu-s2-scratch-kernel/`).
3. **The last from-scratch grounder Kaggle run loaded no data.** `out-grounder/*.log` shows `Dataset ready: train_pairs=0`. Commit #49 changed the loader, but a successful post-#49 run was not found locally.
4. **No exported GGUF uses an importance matrix.** `export_s2.py:143,174` (Q4_K_M) and `actor/export_actor.py:101-104` (Q4_K_M, Q5_K_M, IQ4_XS) call `llama-quantize` with no `--imatrix`, and the repo contains no `imatrix` reference at all. Actor Pro ships as **IQ4_XS**, which is the case where an imatrix most often matters. This is the cheapest accuracy-preserving win in the repo (0 training GPU-h).
5. **GRPO for grounding is very small and uses vanilla GRPO.**
   - The actor-pro `grpo-v1` run was 120 steps, group size 4, 1 prompt per optimizer step, 27.7 min (`~/obuntu-models/actor-pro/grpo-v1/grpo_metrics.json`).
   - It uses the std-normalised advantage, a per-sequence length-normalised log-prob and a KL term (`grpo_ground.py:61-70,260-262`). Dr. GRPO and DAPO identify all three as biased or unnecessary.
6. **The Actor-lite base differs between code and docs.**
   - `actor_text_lite_train.py:25` defaults to `Qwen/Qwen2.5-0.5B-Instruct`.
   - `docs/models/README.md` says Actor Lite is `Qwen3-0.6B`. The `actor-text-lite-qwen3-*` folders suggest the env override `OBUNTU_LITE_BASE` was used.
   - The training loop is batch size 1 with no packing (`:126-128`), and LoRA r=32 (`:59-66`).
7. **The S1 docs mention two encoders.** `train_s1.py` fine-tunes MiniLM (`:163-170`), but the shipped S1 is the from-scratch `obuntu-enc` path (`scratch/train_s1_scratch.py`, per the README). Recommendations below target the scratch path.
8. **The screen detector ships as fp32 ONNX (6.9 MB).** `optimize_onnx_cpu.py`, the static QDQ int8 tool with an fp32 head, gave OCR 4.7x speed at +0.17 pt word accuracy (its own header). It has not been applied to the detector or the grounder.

---

## 1. Per-model table

Legend for cost: **L** = laptop RTX 2000 Ada 8 GB; **K** = Kaggle T4x2 (fp16 only, no bf16) or P100; **CPU** = dev CPU only. Hours are wall-clock GPU hours, estimated.

### 1.1 S1 router / voice intent (from-scratch `obuntu-enc` + 4 heads)

**Current recipe (from code):**

- **Encoder pretraining:** MLM from random init, v2 architecture (RMSNorm, QK-norm, SwiGLU, AttnRes; `scratch/model.py:23-44`), 8L × d384.
  - Kaggle run: lr 1.5e-3, 80k steps, bs 128×2 (`kaggle/obuntu_enc_v2_train.py:133-150`).
  - Schedule: cosine to 5% floor (`scratch/pretrain_mlm.py:139-143`), 30% masking, 70% 128-token windows plus short windows, 5% domain and 20% British mix (`:150-172`).
  - Laptop run: 610M tokens at 12.9 GPU-h (log).
- **Fine-tune:** OneCycle; optional LLRD, R-Drop, SupCon and EMA; 12 epochs, lr 2e-4 (`scratch/train_s1_scratch.py:96-127,153-163,194-252`).
- **Data:** template generators plus the SLURP, MASSIVE, HWU64, CLINC and Snips train splits.
- **Known weaknesses** (`docs/models/obuntu-s1.md`, `cascade.md`):
  - everyday phrasing: 74.3% route accuracy (v3);
  - confidently wrong on negations and questions; a rule guard is needed.

**Top 3 changes:**

1. **Synthetic paraphrase and contrast data from a large local teacher.**
   - Run Qwen3-30B-A3B (Apache-2.0) on this machine with experts in RAM (§3.3).
   - Have it generate colloquial paraphrases, negations, questions and reported speech for the 760 actions plus non-command look-alikes.
   - Decontaminate with `scratch/decontam_sets.py` against every eval set and the trap templates, then retrain heads and encoder.
2. **Soft-label distillation from a bigger S1 teacher.** Train a 12L/d512 `obuntu-enc` S1 (or the S2 2B in classify mode) as teacher, then add KL to the teacher logits on the large unlabeled paraphrase pool. Ship the same 8L student.
3. **Encoder pretraining schedule: WSD instead of cosine-to-5%, and keep training.**
   - At 25M params, 610M tokens is ~24 tok/param. Inference-heavy small models benefit from over-training.
   - WSD lets `--resume` extend a run without re-warming.

**Expected effect:**

1. The largest expected gain is on everyday phrasing and the real-request sets, plus fewer trap misfires. Synthetic data is the main lever when the eval gap is distribution shift.
2. Better calibration at the same latency. This directly helps the cascade thresholds (`act_min_p`, 0.93–0.97).
3. A small MLM-loss gain; transfer to S1 accuracy is uncertain.

**Cost:**

1. ~6–15 h of local teacher generation (GPU + CPU, `--n-cpu-moe`), then <0.5 h L for the S1 fine-tune.
2. ~1 h L (teacher) + 0.5 h L.
3. 0 extra hours if done on the next run; extension costs +10–20 h L or 1–2 K sessions.

**Evidence:**

1. TinyStories 2305.07759 and Cosmopedia (hf.co/blog/cosmopedia): synthetic data trains strong small models. Distilling step-by-step 2305.02301.
2. Hinton KD 1503.02531. Distillation Scaling Laws 2502.08606: KD beats supervised learning when the teacher already exists.
3. MiniCPM WSD 2404.06395. Hägele et al. 2405.18392. Gadre 2403.08540. Sardana 2401.00448.

**Measure:** `tools/bench/s1_compare.py` 7-set macro (90.82% now), everyday-phrasing (70), the voice trap and chat sets from `gen_voice_eval.py`, and the calibration tables via `cascade_calibrate.py` (dev only).

### 1.2 S2 planner (LoRA on Qwen3.5-2B)

**Current recipe (from code):**

- bf16 LoRA r=16, alpha 32, all-linear (`train_s2.py:174,224-225`).
- lr 2e-4, warmup 5% then cosine to 0.05 (`:253-255`).
- AdamW by default, `paged_adamw8bit` optional (`:185,239-243`).
- Chunked LM-head/CE for the 248k vocabulary, max-len 1536, length-bucketed batches, 1 epoch.
- Data: `build_s2_mix.py`, real goals with rule-derived plans, decontaminated.

**Scores:** 98.75% `ask_ok` and 100% `hand_pass` on 400 real tasks.

**Top 3 changes:**

1. **imatrix-calibrated quantisation** at export. Calibrate on S2 train-split prompts plus plans. Compare Q4_K_M, IQ4_XS and Q5_K_M with and without the imatrix.
2. **Sequence-level distillation from a larger local teacher.**
   - Use Qwen3-30B-A3B via `--n-cpu-moe` (§3.3) to write plans for synthetic and real (train) goals.
   - Filter through `planner._clean_steps` and the safety rules, then retrain the LoRA.
   - This also yields a dataset for the smaller S2 in 1.3.
3. **Higher-rank LoRA or a full fine-tune of the 2B is not first priority.** Scores are near ceiling; see "don't bother".

**Expected effect:**

1. Should recover part of the Q4 gap (size-neutral). The bf16 vs Q4 delta has not been measured for S2: measure it first.
2. Better plans on unseen goal phrasing. Gains are uncertain because the metrics are near ceiling; it is mainly useful as the source data for 1.3.

**Cost:**

1. CPU 0.5–1 h.
2. 10–30 h local teacher generation, then ~3–6 h L for the LoRA.

**Evidence:**

1. llama.cpp imatrix, PR #4861 (github.com/ggml-org/llama.cpp/pull/4861). AWQ 2306.00978 and GPTQ 2210.17323: activation-aware PTQ beats naive rounding.
2. GKD 2306.13649; Distilling step-by-step 2305.02301.

**Measure:** `tools/training/eval_s2.py` (ask_ok, hand_pass, real held-out 400) on each GGUF quant, not just bf16.

### 1.3 S2-scratch (135M Llama, 16 layers, d768, GQA 12/4, 16k BPE, tied embeddings)

**Current recipe:**

- Architecture: `kaggle/s2_scratch_train.py:120-134`.
- Data: 45k FineWeb-Edu docs, truncated to 4k chars, packed to 30M tokens (`:55-63,152`).
- Training: 3,500 steps, lr 6e-4, warmup 6%, cosine to 0.05 (`:159-166,190`). SFT for 1,200 steps at 2e-4 on ToolACE plus 4k templated plans.
- Multi-GPU: `DataParallel` (`:138-139`).

**Top 3 changes:**

1. **Fix the token budget.**
   - Pre-tokenise FineWeb-Edu once into uint16 shards as a Kaggle dataset; `scratch/prepare_corpus.py` already does `.u16`.
   - Train for ≥2.7B tokens (20 tok/param), ideally 5–10B.
   - Use DDP instead of DataParallel, a WSD schedule, and resume across 12-h sessions.
   - Mix in code/JSON and tool-call data. Up to ~4 epochs of repeated domain data is fine.
2. **Use the S2-2B (or Qwen3-30B-A3B) as teacher.**
   - SFT on teacher-written plans: sequence KD, many more rows than the 4k templates.
   - Token-level logit KD is impossible across different tokenizers (248k vs 16k). Use sequence-level KD, or retrain the scratch model with a pruned Qwen tokenizer if logit KD is wanted.
3. **Architecture and optimizer at the same params.**
   - MobileLLM-style deep-thin, e.g. 30L × d576, GQA, tied embeddings, ≈125M.
   - Muon for 2D hidden weights; AdamW for embeddings, norms and head.

**Expected effect:**

1. The largest lever. The model is currently far into the under-trained regime, so loss and JSON validity should improve a lot. No numbers are claimed.
2. Closes the gap to the 2B on the planner format and safety flags at ~1/8 the GGUF size.
3. Architecture: MobileLLM reports +2.7% average at 125M versus prior SOTA. Muon: 1.35x faster to a target loss in the NanoGPT speedrun (124M-class, the same scale as ours).

**Cost:**

1. 2–4 K sessions (24–48 h). Estimate: ~130M tok/h on T4x2 at 135M; calibrate.
2. Teacher generation as in 1.2, then 1 K session.
3. 0 extra hours (same run).

**Evidence:**

1. Chinchilla 2203.15556; Muennighoff 2305.16264 (≤4 epochs ≈ unique data); FineWeb-Edu 2406.17557; WSD 2404.06395 and 2405.18392.
2. MiniLLM 2306.08543; GKD 2306.13649.
3. MobileLLM 2402.14905; Muon (kellerjordan.github.io/posts/muon) and 2502.16982.

**Measure:** `eval_s2.py` on the same 400 real tasks (ask_ok, hand_pass, JSON parse rate). Also track val loss on held-out FineWeb-Edu.

**Honest view:** unless an MIT, zero-third-party-weights planner is a requirement, distilling S2 into a 0.6B Apache base (1.4) gives more per GPU-hour.

### 1.4 Actor-lite text (Qwen2.5-0.5B / Qwen3-0.6B, LoRA r=32, English vocab-pruned)

**Current recipe:**

- `kaggle/actor_text_lite_train.py`: LoRA r32 alpha64 on all projections (`:59-66`).
- 3 epochs, accum 8, lr 2e-4, cosine to 5% (`:94-112`).
- **Micro-batch of 1 sequence, no packing** (`:126-128`), max-len 2048.
- Vocabulary pruned after training (`training/prune_vocab_en.py`).

**Scores:** public-elements 100%, **gym-steps 71.64%**, type_acc 93.53%.

**Top 3 changes:**

1. **Full fine-tune instead of LoRA.**
   - 0.6B full FT fits on a T4 16 GB with 8-bit AdamW plus gradient checkpointing, and on the laptop with paged 8-bit AdamW or APOLLO-Mini (§3.2).
   - Add length-bucketed batching; reuse `train_s2.make_batches`.
2. **Distil from the bigger actors.**
   - Label throwaway-VM and Gym text observations with actor-pro (4B) or S2-2B text answers.
   - For same-tokenizer pairs (Qwen3-0.6B ← Qwen3-4B family), add top-k logit KD. Teacher top-k can be precomputed offline with llama-server `n_probs`, so the teacher never sits in training VRAM.
3. **Imatrix for its Q4_K_M** (as 1.2).

**Expected effect:**

1. LoRA r=16–32 "learns less" than full FT on new skills. gym-steps is a new-skill metric, so a gain is expected. Bucketing gives several-x throughput (no number claimed).
2. Raises gym-steps toward the teacher at unchanged size and latency.
3. Accuracy-neutral or positive at Q4.

**Cost:**

1. 2–4 h K.
2. Generation 5–10 h L, then 3 h K.
3. CPU <0.5 h.

**Evidence:**

1. LoRA Learns Less and Forgets Less 2405.09673 (r=256 ≈ full FT); 8-bit optimizers 2110.02861; APOLLO 2412.05270.
2. MiniLLM 2306.08543; GKD 2306.13649; DistiLLM 2402.03898.
3. llama.cpp PR #4861.

**Measure:** the `gym-steps`, `type_acc` and `public-elements` suites (`actor/eval_actor.py`) on the pruned Q4_K_M GGUF.

### 1.5 Actor / Actor Pro (GUI-Owl-1.5 2B / 4B, LoRA/QLoRA plus GRPO, 3-stage GroundCascade)

**Current recipe:**

- `actor/train_actor.py`: LoRA r32, lr 6e-5, accum 8, max_pixels 1.35M (≈ the 1536-px inference default), warmup then cosine to 10%; `--qlora` NF4 for the 4B (`:30-40,93-94,104`).
- RLVR in `actor/grpo_ground.py`:
  - reward = 0.2 format + 1.0 inside bbox + 0.3·exp(−4·dist) (`:37-58`);
  - std-normalised group advantages (`:61-70`);
  - G=4, lr 5e-6, KL β 0.04, temperature 0.75 (`:142-146`);
  - **one prompt per update**; zero-variance groups are skipped but their rollouts are still paid for (`:228-233`).
- Export: IQ4_XS or Q5_K_M with no imatrix.

**Scores:** ScreenSpot-Pro 54.5% (2B) and 63.2% (4B); OSWorld-G 57.1% and 67.5%.

**Top 3 changes:**

1. **imatrix plus a measured quant ladder for Actor Pro** (IQ4_XS ± imatrix, Q4_K_M ± imatrix, Q5_K_M).
   - For the 2B, Q8 vs Q4_K_M already measured −4 pt (86→82, ±3.5 noise, `docs/models/ai-latency.md`).
   - Calibration text = training-split prompts and answers. *Not verified:* whether `llama-imatrix` can include image-token activations for mtmd models. If it cannot, calibrate on the text side only; the LM weights are what get quantised.
2. **GRPO v2, in `grpo_ground.py`:**
   - Dr. GRPO advantages: no std division; token-sum loss instead of per-sequence mean.
   - Drop or reduce the KL (DAPO).
   - Dynamic sampling: pre-filter prompts by SFT pass@G so groups are mixed-outcome, and fill each update with ≥8 prompts.
   - G = 8.
   - Gaussian point reward instead of the ad-hoc exp shaping (GUI-G²).
   - Run for 10x more steps.
3. **Distil 4B → 2B (same family) for the CPU tier.**
   - Pseudo-label additional public and throwaway-VM screens with the 4B cascade, then filter by stage agreement.
   - Add top-k coordinate-token KD from the 4B, precomputed offline.

**Expected effect:**

1. A size-neutral accuracy recovery of unknown magnitude at 4-bit. Must be measured on all 5 suites.
2. Moves point accuracy on hard targets. GUI-G1, GUI-G², SE-GUI and UI-R1 all report large ScreenSpot-Pro gains from RL with a few thousand samples (their numbers, other bases). Ours will be smaller because the SFT base is already strong.
3. Narrows the 2B–4B gap (8.7 pt on SS-Pro) without increasing the 2B's runtime cost.

**Cost:**

1. CPU 1 h plus ~4 h L of eval.
2. 6–12 h L. The QLoRA 4B fits now; rollouts dominate.
3. 10–20 h L of labelling and logits, then 6–10 h L of training.

**Evidence:**

1. PR #4861; AWQ 2306.00978.
2. DeepSeekMath/GRPO 2402.03300; Dr. GRPO 2503.20783; DAPO 2503.14476; GUI-G² 2507.15846; GUI-G1 2505.15810; UI-R1 2503.21620; SE-GUI 2505.12370; GUI-R1 2504.10458.
3. Minitron 2407.14679 (KD retraining after compression); Distillation Scaling Laws 2502.08606.

**Measure:** `actor/bench_industry.py` with the same cascade flags. Report ScreenSpot-v2 and OSWorld-G on dev only; **never tune on ScreenSpot-Pro**. Use the internal 5-suite (`eval_5suite_*.json`) for go/no-go.

### 1.6 From-scratch grounder (~26M: ConvNeXt-FPN + byte transformer + cross-attention heatmap)

**Current recipe:**

- `kaggle/grounder_scratch_train.py`: 640×384 input (`:45-46`), 6,000 screens × 12 pairs, 12 epochs, bs 24/GPU, lr 4e-4 (`:320-324`).
- CenterNet focal heatmap + L1 offset + 2×L1 wh loss (`:246-256,524-527`); warmup then cosine (`:512-515`).
- Last logged Kaggle run had 0 training pairs.

**Top 3 changes:**

1. **Get one real run** (post-#49 loader) and add an overfit-100-pairs smoke test before any Kaggle job.
2. **Initialise the vision trunk from our own screen detector** (MIT, trained on GroundCUA boxes, `training/screen/detect.py`) rather than random init.
   - Or pretrain the ConvNeXt on detection first: a curriculum of "where is any element" before "which element".
3. **Pseudo-label with actor-pro and run as a cascade.**
   - The 4B labels many unlabeled public and throwaway-VM screens: points, plus heatmap KD if the teacher's top-k coordinate probabilities are used.
   - At inference, run the grounder on 2–3 zoom crops (like `GroundCascade`), because 640×384 cannot resolve 4K-screen icons.

**Expected effect:**

1. Without it there is no model.
2. Big data efficiency for a from-scratch CNN on ~72k pairs. Expect faster convergence and better unseen-app accuracy (directional).
3. Much more data at zero labelling cost. Zoom cascades are the most robust ScreenSpot-Pro lever in the literature.

**Cost:**

1. 0.5 h L for the smoke test, then 1 K session.
2. 0.5 h L to wire.
3. ~10 h L of labelling (shared with 1.5 #3), then 1 K session.

**Evidence:**

2. Transfer and pretraining standard practice; no specific paper verified for UI.
3. ScreenSpot-Pro/ScreenSeekeR 2504.07981; RegionFocus 2505.00684; ZoomClick 2512.05941.

**Measure:** the unseen-app val pairs the script already holds out, plus `eval_grounding.py` on dev screens. Compare against actor-pointer on the 684 GroundCUA held-out set.

### 1.7 From-scratch STT (FastConformer-CTC, 12L, d320, ~29.6M, 4x subsampling, BPE-1024)

**Current recipe:**

- `kaggle/stt_scratch_train.py:103-191`: macaron Conformer, pre-LN plus a per-block out-LN, conv k=9 with GroupNorm, sinusoidal positional encoding, `nn.MultiheadAttention`.
- Data: ~38k LibriSpeech utterances (14k/14k/10k from the 100/360/500 splits), FLEURS and MInDS-14 (`:234-262`). Roughly 130 h, not the full 960 h.
- SpecAugment: 2 frequency masks ≤12 bins and 2 time masks ≤30 frames (`:313-320`). Weak compared with standard recipes.
- AdamW lr 1e-3, warmup 8%, cosine (`:240,298-301,368-372`); DataParallel; fp16 on T4.
- **Result: WER 1.0 everywhere, loss stuck at ~6.3.**

**Top 3 changes:**

1. **Debug ladder on the laptop (cheap, 29M params):**
   - (a) Overfit 200 utterances; loss must go to ~0.
   - (b) Char vocabulary (29 symbols, already in the file) before BPE-1024.
   - (c) LR sweep 3e-4 / 5e-4 / 1e-3 with longer warmup; no DataParallel; fp32 CTC (already).
   - (d) Sort or bucket by length.
   - (e) Mask padded frames in the conv module (currently GroupNorm and the depthwise conv see padding).
2. **Once it learns:**
   - Train on the full LibriSpeech 960 h.
   - Use standard-strength SpecAugment: more and larger time masks (≈ adaptive 5% of length × ~10), 2 frequency masks of 27 bins.
   - Add speed perturbation.
   - Use more permissive data. Common Voice (CC0) and MLS-English (CC-BY-4.0): licences *not verified here*, check before use.
3. **Pseudo-labels from our shipped distil-whisper-small.en (MIT)** on unlabeled permissive audio. This is KD by data, the Distil-Whisper recipe in reverse.

**Expected effect:**

1. Fixes the 1.0 WER.
2. Standard recipe territory. SpecAugment alone gave large LibriSpeech gains in the original paper.
3. More hours of in-domain (British, command) speech at no labelling cost.

**Cost:**

1. 2–4 h L.
2. 2–3 K sessions.
3. CPU/L ~5 h of pseudo-labelling.

**Evidence:**

1. Engineering, not research.
2. SpecAugment 1904.08779; Fast Conformer 2305.05084. "BPE size for CTC" study: *not verified*, so A/B 256/512/1024 yourself.
3. Distil-Whisper 2311.00430; Moonshine 2410.15608 (small from-scratch ASR is competitive).

**Measure:** LibriSpeech test-clean/other n=200 (already in the script) plus MInDS-14 en-GB held-out, then the AA-WER harness used for STT EN.

**Note:** STT EN (distil-whisper LoRA) is what ships. Until the scratch model beats it on the same sets, this is research, not product.

### 1.8 OCR, screen detector, verifier, actor-pointer

| Model | Current (code) | Top changes | Expected effect | Cost | Evidence |
|---|---|---|---|---|---|
| OCR (CRNN-CTC, 1.44M) | `ocr/train.py:165-178`: AdamW, time-budgeted cosine; static QDQ int8 | (1) Nothing big. (2) Line-level crops and Obuntu fonts in synth (their own "next" list). | Small | <1 h L | — |
| Screen det (CenterNet) | `screen/detect.py:344-345`: OneCycle lr 2e-3; ships **fp32** | (1) `optimize_onnx_cpu.py` static QDQ int8 with fp32 heads; measure F1. (2) Train at the 768 px it is already used at (`OBUNTU_SCREEN_DET_SIZE`). | Expect ~2–4x CPU speed if it behaves like OCR (4.7x there); accuracy must be measured. | CPU 0.5 h | `optimize_onnx_cpu.py` header (own measurement) |
| Verifier (2 linear heads) | `verifier/vtrain.py` | Data-limited (209 observable episodes); no research lever. | — | — | — |
| Actor-pointer (obuntu-enc cross-encoder) | `actor/train_actor_pointer.py:268-300` | Inherits any `obuntu-enc` improvement (1.1 #3). Already 100% on its held-out set, so find a harder eval first. | — | — | — |

### 1.9 Actor vision-lite (SmolVLM2-500M LoRA)

**Current recipe:** `kaggle/actor_vision_lite_train.py:24,170-192,207-209`: LoRA r32, lr 1.5e-4, ≤1,200 steps, images thumbnailed to 1024 px.

**Recommendations:**

- Treat it as a distillation target of the 2B/4B actor (pseudo-labels as 1.5 #3).
- Use crop-zoom at inference. At 1024 px a 500M VLM cannot see 4K-screen icons.
- Do not invest further until the from-scratch grounder (1.6) is compared against it. Both target the same CPU tier, and the grounder is ~20x smaller.

---

## 2. Ranked backlog (one PR each, ranked by expected gain per GPU-hour)

| # | Task | Script(s) | Cost | How to measure success |
|---|---|---|---|---|
| 0a | **Real-bf16 gate + DDP on 2xT4** (§6 A1, A2): one shared `amp_dtype()` helper. Replace DataParallel and `device_map="auto"` with DDP or a single GPU. | the 7 trainers listed in §6.0 A1; DataParallel and device_map sites in A2 | 0 h (code) + 200-step A/B per script | tok/s and peak memory before and after on T4; loss curves overlap |
| 0b | **Logits only where labels are; one image pass per sample; GRPO batched forwards** (§6 A3–A5) | `actor_text_lite_train.py`, `actor_vision_lite_train.py`, `train_vlm_grounding.py`, `grpo_ground.py`, `train_actor.py` | 0 h (code) | Peak memory down; same dev metric |
| 1 | **imatrix in every GGUF export**: `llama-imatrix` on training-split prompts and answers, pass `--imatrix` to `llama-quantize`; write the quant ladder and deltas into `export.json`. | `training/export_s2.py`, `training/actor/export_actor.py`; new `tools/training/make_imatrix.py` (calibration text from train splits only; assert no `.EVAL_ONLY`) | CPU 1–2 h + L ~4 h eval | Per model: bf16 (or Q8) vs Q4 ± imatrix on `eval_s2.py` and the actor 5-suite plus ScreenSpot-v2 and OSWorld-G. Success = the imatrix closes part of the Q8→Q4 gap at equal file size. |
| 2 | **Finish the scratch-STT fix** (fp16 and bucketing are on the STT fix branch): smoke-test flag (overfit N utterances), char/BPE switch, padded-frame masking in the conv module, DDP, frame-budget batches, fp16 mel shards, LR sweep. | `kaggle/stt_scratch_train.py`; test in `kaggle/tests/` | 2–4 h L | Overfit loss → ~0; then test-clean WER < 1.0 after 1 K session, trending toward the STT EN baseline (4.66% AA-WER clean). |
| 3 | **Static int8 for the screen detector (and grounder ONNX)** with fp32 heads. | `training/optimize_onnx_cpu.py`; `screen/detect.py` export | CPU <1 h | Held-out F1 (0.8172 now) within noise; ms/screen down. |
| 4 | **GRPO v2**: Dr. GRPO advantages (no std division, token-sum), `--kl-beta 0` option, difficulty pre-filter (pass@G ∈ (0,1)), ≥8 prompts per update, G=8, Gaussian reward option. | `training/actor/grpo_ground.py` | 6–12 h L | Actor 5-suite, OSWorld-G and ScreenSpot-v2 vs `grpo-v1` at the same quant. Track the fraction of zero-variance groups (should fall) and reward vs steps. |
| 5 | **S1 synthetic paraphrase and contrast set via a local big teacher** (Qwen3-30B-A3B, `--n-cpu-moe`), decontaminated, plus soft labels. | new `tools/datasets/gen_s1_paraphrase.py`; `scratch/train_s1_scratch.py` (`--teacher-logits` KL term) | 6–15 h local gen + <1 h L | 7-set macro, everyday phrasing, trap set false-act rate, calibration (ECE), at unchanged threshold policy. |
| 6 | **Actor-lite full FT + length bucketing + teacher data**; fix the base default to Qwen3-0.6B to match the docs. | `kaggle/actor_text_lite_train.py` | 3–6 h K | gym-steps (71.64% now), type_acc and public-elements on the pruned Q4_K_M. |
| 7 | **WSD schedule + session chaining** (`--decay_frac`, resume-safe) for every from-scratch trainer. | `scratch/pretrain_mlm.py:139-143`; `kaggle/s2_scratch_train.py:166`; `grounder_scratch_train.py:512-515`; `stt_scratch_train.py:368-372` | 0 h (code) | Equal or lower final val loss vs cosine at the same tokens, plus resumable checkpoints that can extend runs. Check on the encoder: MLM val loss and S1 macro. |
| 8 | **S2-scratch token budget**: offline pre-tokenised shards (Kaggle dataset), DDP, WSD, ≥2.7B tokens, deep-thin 30×576 config option, optional Muon for 2D weights. | `kaggle/s2_scratch_train.py`; reuse `scratch/prepare_corpus.py` | 24–48 h K | Held-out FineWeb-Edu loss; after SFT, `eval_s2.py` ask_ok/hand_pass and JSON parse rate. |
| 9 | **Grounder: init from the screen-det trunk + pseudo-labels from actor-pro + zoom-crop inference.** | `kaggle/grounder_scratch_train.py`; label script in `training/actor/` | ~10 h L + 1 K | Unseen-app val accuracy; `eval_grounding.py` dev screens; latency on CPU. |
| 10 | **4B → 2B actor distillation** (pseudo-labels plus offline top-k coordinate KD). | `training/actor/train_actor.py` (`--kd-file`, KL on answer tokens) | 15–30 h L | 2B 5-suite, OSWorld-G and ScreenSpot-v2 vs the current 2B at the same Q5_K_M. |
| 11 | **Upcycle S2-scratch to a small MoE** (see §3.4). Only after #8 produces a good dense checkpoint. | new `tools/kaggle/s2_scratch_moe.py` (Qwen3-MoE or Mixtral HF config for GGUF export) | 24–36 h K | Same evals as #8 at equal active params; RAM and tok/s on a CPU-only 8 GB profile. |

Items 0a and 0b are pure engineering. They make every later Kaggle hour count: T4 runs currently use emulated bf16, and two-GPU runs mostly use one GPU. Items 1–3 are nearly free and protect or speed up what already ships. Items 4–6 are the best accuracy per GPU-hour. Items 7–11 are the "bigger model on the same compute" track (§3).

---

## 3. Training and running BIGGER models on this exact machine

Hardware facts:

- **Laptop:** RTX 2000 Ada Laptop 8 GB (bf16 and fp8-capable Ada; measured ~21k tok/s on a 25M encoder at seq 128), 62 GiB RAM, 28 threads, NVMe.
- **Kaggle:** T4 16 GB ×2 (fp16 tensor cores, **no bf16**, so fp32 master weights or fp16 with a loss scaler are needed), or a P100 16 GB (no tensor cores; slow for transformers). 12-h sessions, 2 concurrent.

### 3.1 Memory rules of thumb (bytes per parameter, excluding activations)

| Regime | Weights | Grads | Optimizer | ≈ B/param | Max params, laptop 8 GB (~6.5 GB usable) | Max params, one T4 16 GB (~14.5 GB) |
|---|---|---|---|---|---|---|
| Mixed-precision AdamW (fp32 master + m, v) | 2 + 4 | 2 | 8 | ~16 | **~0.35B** | ~0.85B (2xT4 with FSDP ~1.6B) |
| bf16 weights + 8-bit AdamW (bnb, paged), fp32 master kept | 2 + 4 | 2 | 2 | ~10 | ~0.6B | ~1.4B |
| bf16 pure + 8-bit AdamW (no master; laptop only, risk of bf16 update underflow) | 2 | 2 | 2 | ~6 | ~1B | n/a (no bf16) |
| GaLore / APOLLO-Mini (low-rank or rank-1 optimizer state, per-layer update) | 2 | ~0–2 | ≪1 | ~3–4 | **~1.5B full-parameter** | ~3B |
| ZeRO-Offload (fp32 master + Adam on CPU RAM, 12 B/param; fp16 weights + grads on GPU) | 2 GPU | 2 GPU | 12 CPU | GPU ~4, CPU ~12 | ~1.5B (GPU-bound); CPU side allows ~4.5B | ~3B |
| QLoRA (NF4 base ~0.55 B/param + LoRA + 8-bit optimizer on LoRA) | ~0.55 | LoRA only | LoRA only | ~0.6 | **~7–8B text** at short seq; **4B VLM** (done) | ~14B text; 8B VLM |

Activations add 1–3 GB at seq 1–2k even with gradient checkpointing, so the numbers above are ceilings. Required ingredients regardless of regime:

- gradient checkpointing (already used);
- chunked or fused cross-entropy for large vocabularies (already in `train_s2.py`; Liger 2410.10989 and Cut-CE 2411.09009 do the same in a kernel);
- packing or length bucketing;
- SDPA/flash attention.

Evidence for the regimes: 8-bit optimizers 2110.02861; GaLore 2403.03507 (7B pretraining on a 24 GB card; Q-GaLore 2407.08296 on 16 GB); APOLLO 2412.05270 (1/8 to 1/1024 of AdamW optimizer memory, AdamW-level results in their 60M–7B tests; a 2026 survey cautions that such claims need careful accounting); ZeRO-Offload 2101.06840 (13B on one V100 32 GB); QLoRA 2305.14314.

### 3.2 What is realistic to TRAIN here

| Use | Laptop 8 GB | Kaggle T4x2 | Comment |
|---|---|---|---|
| Pretrain from scratch (dense) | ≤ ~150M is compute-sensible. Memory allows 350M (AdamW) or ~1B (APOLLO), but tokens/h is the limit: at ~6 TFLOP/s effective, 135M ≈ 27M tok/h, so 20 tok/param = ~100 h. | ≤ ~150–200M per few sessions. At ~30 TFLOP/s (estimate), 135M ≈ 130M tok/h, so 2.7B tokens ≈ 2 sessions; 360M ≈ 50M tok/h, so 7B tokens ≈ 12 sessions. | Compute is the binding constraint, not memory. Get "bigger" via §3.4–3.5 rather than bigger dense pretraining. |
| Full fine-tune | ≤ 0.6B comfortable (8-bit AdamW); ≤ 1.5B with APOLLO-Mini or GaLore, or with ZeRO-Offload using 62 GB RAM (slower; CPU Adam on 28 threads) | ≤ 1.5B per GPU; ~3B with FSDP over 2 T4 + 8-bit optimizer | Full FT beats LoRA on new skills (2405.09673). Use for actor-lite and the S2-distilled 0.6B. |
| LoRA / QLoRA | 4B VLM (done); 7–8B text at seq ≤1k | 8B VLM; ~14B text | For a bigger planner teacher or Actor at 8B, if a permissive 8B GUI base exists. |
| MoE fine-tune | Small MoEs (≤3B total, e.g. Granite-3.1-1B-A400M, Apache-2.0) with full FT or LoRA | ~7B-total MoE (OLMoE-1B-7B, Apache-2.0) with QLoRA | Qwen3-30B-A3B needs ~17.5 GB for 4-bit QLoRA per Unsloth's docs: **not** trainable on 8 GB or 16 GB. Use it only as an inference teacher. |
| RL (GRPO) | 4B QLoRA (done) | 4B in bf16 LoRA on one T4 (fp16) with rollouts on the other | Rollout-bound. Use dynamic sampling so no rollouts are wasted. |

### 3.3 Running bigger models here: big sparse teachers in RAM

- llama.cpp keeps attention and routing on the GPU and pushes expert FFN tensors to system RAM with `--n-cpu-moe N` / `--cpu-moe` or `-ot "exps=CPU"`, with `-ngl 99` (guides, e.g. hf.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide).
- Sources disagree on which layers N counts from; read the load log. Newer builds add `--fit` and `--moe-cache-mib`, and the old `--no-mmap`/`--mlock` flags were merged into `--load-mode` per the guide. Check the `obuntu-llm-tune` profiles against the installed build.
- **On this box:**
  - Qwen3-30B-A3B (Apache-2.0) at Q4_K_M is ~17–19 GB of weights (my estimate). It fits easily in 62 GB RAM, with attention, KV and some experts on the 8 GB GPU.
  - Decode speed is set by ~3B active params streamed from RAM. A practical throughput for batch data generation is plausible, but *not measured here*: measure tok/s with `llama-bench` before planning.
  - **Use it as the teacher** for synthetic S1 paraphrases, S2 plans and actor-lite text actions (backlog #5, #6, 1.2 #2). Outputs of Apache-licensed models are usable; keep generation prompts free of eval items.
- **On target devices (4–8 GB RAM CPU laptops):** a 30B MoE does not fit. A small MoE does:
  - Granite-3.1-1B-A400M (1.3B total, 400M active, Apache-2.0) is ~0.8 GB at Q4 (estimate) and should decode near the speed of a 0.4B dense model.
  - Worth one A/B as the actor-lite base against Qwen3-0.6B at equal CPU latency. *No quality comparison verified.*
  - On `gpu_pro` (≥6 GB VRAM) plus 16 GB RAM, OLMoE-1B-7B-class models (6.9B total, 1.3B active) become feasible with experts in RAM.

### 3.4 Sparse MoE: more parameters at the same active compute

- **Sparse upcycling** (2212.05055): copy a trained dense MLP into E experts, add a router and continue training. Their upcycled T5 and ViT models beat the dense continuation using ~50% of the original dense pretraining cost.
  - **Where it fits:** only our own from-scratch models, where our compute is the sunk cost. That means S2-scratch after backlog #8, and possibly `obuntu-enc`.
  - **Not** Qwen bases: we cannot afford the token budget needed to beat a 36T-token-trained dense model.
- **Concrete S2-scratch sizes** (my arithmetic):
  - Dense 135M, 16 layers; FFN = 3×768×2048 ≈ 4.7M per layer, ≈ 75M of FFN in total.
  - 8 experts, top-2: ≈ 135M + 7×75M ≈ **660M total, ~210M active**. Q4 GGUF ≈ 0.4 GB, which fits ultra_low RAM. CPU decode cost is roughly that of a ~210M dense model.
  - Training memory for 660M total with AdamW ≈ 10.5 GB, so it needs a T4 16 GB with 8-bit AdamW (~6.6 GB), or the laptop with APOLLO-Mini.
  - OLMoE (2409.02060) is the open recipe reference: fine-grained 64 experts with 8 active, plus a load-balancing loss.
- **Export constraint:** build it as a HF architecture llama.cpp already converts (Qwen3-MoE / Qwen2-MoE / Mixtral / OLMoE / GraniteMoE classes) so `convert_hf_to_gguf.py` works unchanged. A custom MoE module will not export.
- **Risks at our scale:** router collapse and load imbalance, and small data. Upcycling helps most when continued for a meaningful fraction of the original tokens. Budget 2–3 K sessions after the dense model is good.

- **Conditional memory / Engram** (2601.07372): hashed 2- and 3-gram embedding tables looked up in O(1) and added to
  the residual stream through a gate. Parameters that cost a lookup, not FLOPs, and that can sit in host RAM.
  - **Measured (2026-12-22, `scratch/engram.py` + `scratch/engram_experiment.py`):** on the 5.5M Llama proxy of §3.5
    at equal training FLOPs, equal tokens and equal inference FLOPs per token, tables 2x the dense parameters lowered
    held-out loss by 0.130 nats (2 seeds: -0.137, -0.123; the dense seeds differ by 0.030). A 13-layer dense model of
    about the same total size ended 0.096 *behind* the baseline. Cost: 12% fewer tokens/s; cut to the dense arm's
    GPU time it was still 0.115 ahead (one seed). The gain was 0.097 on a
    1.26M model trained to 35 tokens/param and 0.098 with a 16k vocabulary, so expect less than 0.13 at S2-scratch's
    24 tokens/param. Numbers, limits, the llama.cpp addition it needs and the Kaggle A/B recipe are in
    [engram-ngram-memory.md](engram-ngram-memory.md). Not yet tested at S2-scratch size or in llama.cpp.

### 3.5 Parameter sharing, looped depth and model growth

- **Model growth / G_stack** (2405.15319): train a shallow model, then duplicate its layers depthwise and continue. They report reaching a 7B baseline's loss with 194B instead of 300B tokens (54.6% speedup).
  - **Use:** grow S2-scratch from 8 → 16 (or 15 → 30) layers, or `obuntu-enc` 6 → 12 layers, from the existing trained checkpoint, instead of training the bigger model from random init.
  - Cheap to implement: copy state_dict blocks. Evidence is from much bigger models, so gains at 25–135M are *uncertain*. Validate on MLM or val loss at equal tokens.
  - **Measured (2026-12-21, `scratch/grow.py` + `scratch/growth_experiment.py`):** on a 5.5M → 8.4M Llama proxy at equal training FLOPs (8 tokens/param for the small model), stacking did not pay. The grown 1.54× model ended 0.011–0.016 nats behind the small model trained with the same compute, and level with or ahead of the big model from random init (2 seeds). Numbers, limits and the S2-scratch recipe are in [s2-scratch-shards.md](s2-scratch-shards.md#growing-the-model-mid-run). Not tested at a longer budget, where the order may change.
- **Looped / recursive transformers:**
  - Relaxed Recursive Transformers (2410.20672): convert a pretrained model to shared layers plus per-loop LoRA, roughly matching the full model at a fraction of the unique params.
  - Recurrent depth (2502.05171): train a looped block and scale test-time compute.
  - MobileLLM-LS (2402.14905): block-wise weight sharing, +0.7/0.8% at 125M/350M.
  - **Constraint for us:** GGUF/llama.cpp has no shared-layer or looped architecture. Exporting duplicates the weights, so file size, RAM and compute end up the same as the unshared model and the benefit disappears.
  - ONNX can reuse initialisers, but our ONNX models are already 3–20 MB and latency-bound, not size-bound.
  - **Verdict:** research only, not product, for now. See the don't-bother list.

### 3.6 Pruning plus distillation: bigger to smaller without losing accuracy

- Minitron (2407.14679, 2408.11796) prunes width or depth of a trained model, then KD-retrains it with up to 40x fewer tokens than from scratch. Sheared-LLaMA (2310.06694) does targeted structured pruning plus dynamic batch loading at ~3% of the compute.
- **Candidate:** S2 Qwen3.5-2B → ~1B for `cpu_standard` speed, distilled from the S2-2B LoRA model.
  - **Caveat:** Qwen3.5 uses hybrid Gated-DeltaNet layers (`train_s2.py:32`). Pruning tooling (NeMo/Minitron, Sheared) targets standard attention and MLPs. Expect custom work; *no verified tooling* for this hybrid.
  - Cheaper route: sequence-level KD from S2-2B into Qwen3-0.6B (standard Qwen3 architecture, already proven in our GGUF and pruning pipeline). The vocabularies differ, so no token-level KD.
- Our existing English vocabulary pruning (`prune_vocab_en.py`) is lossless by construction for English strings. Keep it. It is the one "compression" that is free.

### 3.7 Accuracy-preserving compression ladder (apply in this order; measure after each)

1. **Lossless:** English vocabulary pruning (done), static int8 ONNX with fp32 heads (done for OCR; extend to the detector and grounder), q8_0 KV cache (done; measured as accuracy-neutral for the 2B).
2. **PTQ with calibration:** imatrix for every GGUF (backlog #1). Prefer K-quants or IQ4 with an imatrix over plain Q4. Keep Q8_0 where image encoding dominates latency anyway: the 2B measurement showed Q4 is no faster than Q8 there.
3. **Distil-recover:** a short KD fine-tune of the quantised model against the bf16 teacher. LLM-QAT 2305.17888 and EfficientQAT 2407.11062 show QAT recovers low-bit loss. Recreating llama.cpp's exact k-quant grids inside PyTorch QAT is nontrivial (*no verified off-the-shelf tool*), so the practical form is QLoRA-style fine-tuning on a 4-bit base, merged and re-quantised. Only do this if step 2 leaves a measurable gap.
4. **Do not go below 4-bit** for shipped models without QAT. ParetoQ 2502.02631 shows 2–3-bit can be Pareto-good *with QAT*, not PTQ.

---

## 4. Additional technique notes by research area

### 4.1 Data
- **FineWeb-Edu** is already used. Prefer the `int_score >= 3` default subset and pre-tokenise it once.
- **DCLM-style fastText quality classifiers** (2406.11794) are worth it only if we build our own domain corpus (desktop and Linux help text, GOV.UK). Train the classifier on a few thousand labelled docs.
- **DoReMi** (2305.10429) needs proxy-model runs. At our token budgets, a hand-set mix plus ablations on the encoder (it already has `--domain_frac` and `--british_frac`) is cheaper.
- **Repetition:** ≤4 epochs of domain or synthetic data is fine (2305.16264). Beyond that, the value decays.
- **Decontamination:** keep using `decontam_sets.py` and `tools/datasets/decontam.py` on every synthetic generator output. Teacher LLMs can regurgitate benchmark-like items.

### 4.2 Small-model recipes
- **Tokenizer size:** 16k for 135M is reasonable. The vocabulary scaling law (2407.13623) says optimal vocabulary grows with compute, so small models want small vocabularies. The STT's 1024 BPE is plausible; A/B it once the model learns.
- **SmolLM2/SmolLM3:** multi-stage data annealing, with high-quality math, code and instruction data concentrated in the decay phase. This maps onto WSD: put the ToolACE and plan data in the decay phase rather than a separate SFT stage. Treat it as a recipe idea; not verified for our scale.

### 4.3 Optimisers and schedules
- **Muon** fits our from-scratch transformers (S2-scratch, `obuntu-enc`, grounder text tower). Keep AdamW for embeddings, norms, heads and convolutions.
- **muP** (2203.03466) pays off when sweeping HPs on a small proxy and transferring to a bigger model. Useful only if we start growing models (§3.5); otherwise do direct LR sweeps, which are cheap at 25–135M.
- **Batch-size warmup:** critical batch size scales mostly with data size (2410.21676). Our runs are small-data, so small batches are fine; not a priority.
- **Sequence-length warmup** (2108.06084): helps stability at large batch and LR. Low priority, but cheap for S2-scratch: 128 → 512.

### 4.4 Vision-token efficiency (actor)
- **Already done:** the image-resolution knee (1536 px) measured, the 3-stage zoom cascade, flash attention and q8 KV.
- **Next:**
  - make the stage-1 pass cheaper (lower `--image-min-tokens` on stage 1 only, since stages 2–3 recover precision on the crop);
  - measure the accuracy/latency frontier on dev screens.
- **ToMe** (2210.09461), **FastV** (2403.06764), **ShowUI token selection** (2411.17465) and **GUI-KV** (2510.00536) all need changes inside the vision or LM forward pass. llama.cpp/mtmd has no hook for them, and inferd is a libllama client.

### 4.5 Speech
- **TDT** (2304.06795) and streaming are worth considering only after a working CTC baseline exists and beats the shipped distil-whisper on latency at equal WER.

---

## 5. Don't bother (at our scale and hardware)

| Technique | Why not (for us) |
|---|---|
| Training or fine-tuning Qwen3-30B-A3B or other ≥14B models locally | Needs ~17.5 GB for 4-bit QLoRA (Unsloth docs). Use as an inference teacher only (§3.3). |
| Large dense from-scratch pretraining (≥300M) | Compute-bound: 20 tok/param for 360M is ~12 Kaggle sessions (estimate). Growth, upcycling or distillation give more per GPU-hour. |
| Looped / recursive / shared-layer transformers for shipped GGUF models | llama.cpp has no such architecture. Export duplicates the weights, so the size and RAM benefit disappears. Research only. |
| FastV / ToMe / ShowUI-style visual token pruning at inference | No hook in llama.cpp/mtmd or inferd. The zoom cascade plus resolution tuning already capture most of the win. |
| Speculative decoding for the actor | Outputs are ~20 tokens and latency is image prefill (`ai-latency.md`), so drafting does nothing. For S2 on CPU it might help JSON decode, but llama.cpp drafts need the same vocabulary. Try llama.cpp's n-gram/lookup decoding first; *speedup not verified*. |
| Tiny fixed KV cache for "unlimited" context ("Merc") | Reproduced: 4.2M tokens in 7 MiB, and 0 of 250 planted facts recalled. Text lookup does the remembering; see [long-context-recall.md](long-context-recall.md). |
| KIVI-style 2-bit KV cache | Contexts are ≤4k and q8_0 KV already saves the memory that matters. llama.cpp offers q4_0/q8_0 KV, not KIVI. |
| Sub-4-bit PTQ (IQ2/IQ3) or BitNet b1.58 (2504.12285) | Loses accuracy without QAT, and native 1-bit requires pretraining from scratch at multi-trillion-token scale. Violates "don't lose". |
| DoReMi-style learned mixtures | Needs extra proxy-model runs. At our token counts a manual mix plus one or two ablations is cheaper. |
| Higher-rank LoRA / full FT on S2-2B right now | S2 is at 98.75% ask_ok and 100% hand_pass, with no headroom to measure. Spend on quantisation fidelity and the smaller distilled planner instead. |
| Sparse upcycling of Qwen/GUI-Owl bases | Beating a trillions-of-tokens dense base needs a continued-training budget far beyond ours. Upcycle only our own from-scratch models. |
| muP before any growth plan | Direct LR sweeps are cheap at 25–135M. |
| P100 sessions for transformer training | No tensor cores. Use T4x2 (fp16 + GradScaler) for anything attention-heavy, and keep P100 for CPU-bound or conv-light jobs. |

---

## 6. Training-efficiency audit, per script

Scope: (1) activations, (2) optimizer states, (3) precision, (4) compute and kernels, (5) data pipeline.

Hardware facts:

- Laptop RTX 2000 Ada = **sm_89**: real bf16, TF32 and FP8 tensor cores.
- Kaggle T4 = **sm_75**: fp16 tensor cores; no bf16, no TF32.
- Kaggle P100 = **sm_60**: no tensor cores; fp16 storage only helps memory.
- `torch.cuda.is_bf16_supported()` returns True on T4 because emulation is counted (default `including_emulation=True` in recent PyTorch). Gate on `torch.cuda.get_device_capability()[0] >= 8` instead, as the STT fix now does.

Not repeated here: STT's fp16-on-T4, length bucketing, the `tokenizers<1.0` pin and fail-fast, which are in the STT fix branch.

### 6.0 Ranked fixes (speedup × ease)

| Rank | Fix | Scripts (file:line) | Expected gain | Ease |
|---|---|---|---|---|
| A1 | **Real-bf16 gate.** Shared helper `amp_dtype()`: bf16 only if capability ≥ 8, else fp16 + GradScaler. Load HF weights in fp16 (not bf16) on T4, with LoRA params in fp32. | `kaggle/s2_scratch_train.py:43-44`, `kaggle/actor_text_lite_train.py:53-55`, `kaggle/actor_vision_lite_train.py:163-166`, `kaggle/grounder_scratch_train.py:315-316`, `scratch/pretrain_mlm.py:204-206` (run on T4 by `kaggle/obuntu_enc_v2_train.py`), `scratch/pretrain_contrastive.py:204-206`, `actor/train_actor_pointer.py:310-311` | Large on T4. Emulated bf16 matmuls do not use tensor cores, and STT reportedly did not train at all. | Trivial |
| A2 | **Two-T4 usage.** Replace `nn.DataParallel` with DDP (`torchrun --nproc_per_node 2`). Replace `device_map="auto"` (which splits one small model across both T4s and runs them sequentially) with `cuda:0` plus DDP, or run two configs concurrently, one per GPU. | DataParallel: `s2_scratch_train.py:138-139`, `grounder_scratch_train.py:410`, `stt_scratch_train.py:297-298`. device_map auto: `actor_text_lite_train.py:55`, `actor_vision_lite_train.py:166` | ~1.5–1.9x on 2xT4 vs ≤1x now. DataParallel also gathers full logits to GPU0: for S2-scratch that is 32×512×16,384 fp32 ≈ 1 GB per step. | Easy–medium |
| A3 | **Never compute vocabulary logits you don't train on.** Pass `logits_to_keep` (answer span) or select labelled positions before the LM head; or use Liger `LigerFusedLinearCrossEntropyLoss` / Cut-CE (2411.09009). | `actor_text_lite_train.py:129-131` (Qwen 151k vocab × up to 2048 positions ≈ 1.2 GB fp32 logits per sequence); `actor_vision_lite_train.py:230-232`; `train_vlm_grounding.py:110-111` (labels → logits over all ~1–2k image tokens); `grpo_ground.py:250-258` (full-sequence logits sliced afterwards). `train_actor.py:126-127` already does it right. | Activation memory down by GBs, enabling larger batches and higher resolution | Easy |
| A4 | **GRPO batching.** One padded forward for all G completions (policy), not G separate forwards each re-encoding the image. Compute reference log-probs once, under `no_grad`, at rollout time, or drop them with β=0 (DAPO). | `grpo_ground.py:236-263` (per-completion loop with 2 forwards each) | ~G×2 fewer vision encodes per prompt; frees time for G=8 and more prompts | Medium |
| A5 | **Process the image once per sample.** `train_actor` and `train_vlm_grounding` run the full processor, including the image, twice per row just to count prompt tokens. Tokenise the prompt text only, or take the image-token count from `image_grid_thw`. | `actor/train_actor.py:110-113`, `train_vlm_grounding.py:104-109`, `actor_vision_lite_train.py:221-222` | ~30–50% less CPU per step (estimate) on a CPU-bound loop | Easy |
| A6 | **Move preprocessing off the main thread.** A `DataLoader(num_workers=3–4, pin_memory=True, persistent_workers=True, prefetch_factor=4)` wrapping the existing encode/collate. | Image decode + LANCZOS in `train_actor.py:103-106`; JPEG decode + crop augment in `grounder_scratch_train.py:419-480`; SpecAugment numpy in `stt_scratch_train.py:313-323`; `train_s1.py:97-105` (tokenises every batch, every epoch); `pretrain_mlm.py:231-234` (numpy batch build in the step loop) | GPU idle time removed; largest for the grounder and actor | Easy |
| A7 | **Multi-query per screenshot.** Run the vision trunk once per screen and the text/heads for all K queries. For VLM SFT, pack several instructions for the same screenshot into one multi-turn sample. | `grounder_scratch_train.py:509-527` (each of up to 12 pairs per screen re-runs the ConvNeXt-FPN); `train_actor.py` rows; `actor_vision_lite_train.py` | Up to ~K× less vision compute for the grounder (K=12); for VLMs, image tokens amortised over turns | Medium |
| A8 | **Pre-packed archives instead of HF streaming** (rate limits hit us). Pre-tokenised `.u16` shards for text (as `scratch/prepare_corpus.py` does); fp16 `.npy` log-mel shards for speech; the existing tar for the grounder (#49). Upload as pinned Kaggle datasets. | `s2_scratch_train.py:57-79` (streams FineWeb and ToolACE each run, tokenises with a Python loop at `:145`); `stt_scratch_train.py:222-232` (streams LibriSpeech, numpy log-mel); `grounder_scratch_train.py:343` (streaming fallback) | Removes 10–60 min of setup per session (estimate) and rate-limit failures; makes runs reproducible | Easy–medium |
| A9 | **Sequence packing / length bucketing for SFT.** Reuse `train_s2.make_batches` (`train_s2.py:88-100`), or use HF padding-free packing (`DataCollatorWithFlattening` + flash/SDPA varlen; *speedup not verified here*). | `actor_text_lite_train.py:124-128` (batch of 1 sequence); `actor_vision_lite_train.py`; `train_actor.py:123` | Several-x tokens/s at equal memory for short rows | Easy |
| A10 | **`torch.compile` + fused AdamW + TF32**, where shapes are stable. | Add `--compile` to the Kaggle MLM runner (`obuntu_enc_v2_train.py:133-150`; the flag exists at `pretrain_mlm.py:203`); S2-scratch (fixed 512 shapes); screen-det. Fused AdamW is missing in `s2_scratch_train.py:160`, `grounder_scratch_train.py:412`, `stt_scratch_train.py:300`, `ocr/train.py:165`. On the laptop, set `torch.backends.cuda.matmul.allow_tf32=True` for fp32 trainers (`train_s1.py`, `train_s1_scratch.py`, `ocr/train.py`, which have no autocast). | 10–40% (directional) | Easy |
| A11 | **Store features in half precision.** STT keeps fp32 log-mels in RAM: ~41k clips × ~1,200 frames × 80 × 4 B ≈ 16 GB (estimate), against ~30 GB Kaggle RAM. Store fp16 and cast on GPU. Grounder: fine (JPEG bytes). | `stt_scratch_train.py:97-100,232,253-262` | Halves host RAM; allows the full 960 h dataset in shards | Easy |
| A12 | **channels_last for convnets.** Also worth trying: LayerNorm-2d instead of GroupNorm in ConvNeXt blocks (GroupNorm is slow in channels_last; *not benchmarked here*). | Grounder `grounder_scratch_train.py:108-120,406`; OCR CRNN convs; (screen-det already does it, `detect.py:335,352`) | 10–30% on conv-heavy nets with tensor cores (directional) | Easy |

FP8 on Ada (torchao float8 training, sm_89+): *not recommended yet.* Our matmuls (d ≤ 768) are too small for the scaling overhead to pay off, and it does not apply on T4. Revisit only for ≥1B full fine-tunes on the laptop.

CUDA graphs: only via `torch.compile(mode="reduce-overhead")` on fixed-shape loops: S2-scratch, MLM, screen-det. Not for VLM or variable-length speech.

### 6.1 Per-script detail

| Script | Activations | Optimizer states | Precision | Compute/kernels | Data pipeline |
|---|---|---|---|---|---|
| `training/train_s1.py` | Tiny model, MAX_LEN 40, padding per batch (`:103`). Fine. | AdamW fp32 (`:167`): fine at 22M | fp32 only; add TF32 on the laptop (A10) | — | Tokenises every batch every epoch (`:97-105`): pre-tokenise once (A6). |
| `scratch/train_s1_scratch.py` | Same batches via `T.batches` (`:212`); R-Drop doubles forwards (`:216-220`), which is expected | AdamW + LLRD groups (`:96-127`); add `fused=True` | fp32; TF32 (A10) | Encoder uses SDPA in training (`model.py` header) | Pre-tokenise (A6) |
| `scratch/pretrain_mlm.py` (+ `kaggle/obuntu_enc_v2_train.py`) | Logits only on masked positions (`model.py:208-213`) ✓; no checkpointing needed at 25M | Fused AdamW (`:189-190`) ✓ | **A1** (`:204`): emulated bf16 on the Kaggle T4 run | `--compile` exists (`:203`) but the Kaggle runner does not pass it (A10) | Pinned, non_blocking ✓ (`:232-234`); batch build is synchronous numpy, so prefetch in a background thread (A6). Data from `.u16` ✓ |
| `scratch/pretrain_contrastive.py` | — | — | **A1** (`:204-206`) | — | Parquet `iter_batches` (`:95`) ✓ |
| `training/train_s2.py` | Gradient checkpointing (`:222`) ✓; chunked checkpointed lm_head CE (`:140-155`) ✓; length-bucketed batches (`:88-100`) ✓ | `paged_adamw8bit` option (`:239-241`); LoRA states are small, so the default AdamW is fine | bf16 on the laptop ✓ | Option: Liger fused linear CE (2410.10989) instead of recompute-checkpointed chunks, which saves the recompute. Needs flash-linear-attention for Gated-DeltaNet (`:32`). | ✓ Best-practice reference in the repo |
| `kaggle/s2_scratch_train.py` | Fixed 512 packed blocks (`:141-150`) ✓; no checkpointing needed at 135M on 16 GB | AdamW, not fused (`:160`); fine memory-wise; add `fused=True` | **A1** (`:43-44`) | **A2**: DataParallel (`:138-139`) gathers the full 16k-vocab logits to GPU0 every step. Then A10 (compile + CUDA graphs at fixed shape). HF Llama defaults to SDPA ✓ | **A8**: streams FineWeb/ToolACE each run (`:57-79`); Python per-doc `encode` loop (`:145`) → `encode_batch` or offline shards; random-index sampling of an in-RAM tensor ✓ |
| `actor/train_actor.py` | Gradient checkpointing (`:76`) ✓; `logits_to_keep` (`:126-127`) ✓; batch of 1 sample per micro-step, accum 8 (`:123,133`) | AdamW on LoRA params (`:87`) ✓; QLoRA option (`:65-71`) ✓ | bf16 autocast, laptop ✓ | — | **A5** double processor call (`:110-113`); **A6** image decode/resize on the main thread (`:103-106`); **A7** pack multiple instructions per screenshot |
| `actor/grpo_ground.py` | Gradient checkpointing toggled around generation (`:200,219`) ✓; **A3** full-sequence logits sliced late (`:250-258`) | AdamW on LoRA (`:176`) ✓ | NF4 base + bf16 compute (`:166-169`) ✓ on the laptop | **A4**: 2 forwards per completion (`:236-263`); rollouts in micro-batches of 2 (`:204-215`) ✓. Note `max_pixels=960*540` (`:161`) and `thumbnail(1280)` (`:186`) differ from the SFT and inference resolution (1.35M px / 1536 px), so RL optimises at a resolution the model is not run at. Raise it once A3/A4 free the memory. | Image loaded per prompt; fine. Pre-filter prompts by difficulty (see §1.5). |
| `training/train_vlm_grounding.py` (not yet run) | Gradient checkpointing (`:88`) ✓; **A3** `labels=` → full-vocab logits over all image tokens (`:110`) | AdamW fixed lr 1e-4, no schedule or clip (`:92-114`) | QLoRA NF4 + bf16 ✓ | — | **A5** double processor (`:104-109`); A6 |
| `actor/train_actor_pointer.py` | One screen per step, accum (`:323-343`) | — | **A1** only if run on Kaggle (`:310-311`); fine on the laptop | Batch several screens with padding | — |
| `kaggle/actor_text_lite_train.py` | Gradient checkpointing (`:56`) ✓; **A9** bs=1 unpacked (`:126-128`); **A3** full 151k-vocab logits (`:129-131`) | AdamW on LoRA (`:100-105`); for full FT (§1.4) use bnb `AdamW8bit` / `PagedAdamW8bit` or APOLLO-Mini | **A1** (`:53-55`): weights loaded in emulated bf16 on T4 | **A2** `device_map="auto"` (`:55`) | Rows pre-tokenised once (`:74-91`) ✓ |
| `kaggle/actor_vision_lite_train.py` | Gradient checkpointing (`:167`) ✓; A3 (`:230-232`); A9 | AdamW LoRA (`:185`) | **A1** (`:163-164`) | **A2** device_map auto (`:166`) | **A5** prompt and full both processed with the image (`:221-222`); A6 |
| `kaggle/grounder_scratch_train.py` | 640×384 at bs 24/GPU; fine. Checkpointing not needed at 26M. | AdamW, not fused (`:412`) | **A1** (`:315-316`) | **A2** DataParallel (`:410`); **A12** channels_last; **A7** vision trunk once per screen | **A6** JPEG decode + crop/resize augmentation in the main thread (`:419-480`); `non_blocking` from unpinned numpy (`:471-477`) is effectively synchronous, so pin first. Pre-packed tar ✓ (#49). |
| `kaggle/stt_scratch_train.py` (beyond the STT fix branch) | Bucketing done. Next: **batch by total frames** (dynamic batch size) rather than a fixed count (`:309`), so short-clip batches are not tiny and long ones don't OOM. | AdamW, not fused (`:300`) | fp16 fixed ✓ | **A2** DataParallel (`:297-298`). `nn.MultiheadAttention` with `need_weights=False` uses SDPA ✓. Conv module ignores padding (`:118-123`, see §1.7). | **A8** streaming LibriSpeech with `trust_remote_code` (`:222-223`); **A11** fp32 mels in RAM; numpy log-mel on the CPU (`:69-100`): compute on GPU (torchaudio or `torch.stft`) or precompute once into shards; SpecAugment on GPU (A6). |
| `ocr/train.py` | Small CRNN, bs 256 ✓ | AdamW, not fused (`:165`) | fp32: add bf16 autocast on the laptop + TF32 (A10) | A12 channels_last for the conv stages; cuDNN GRU ✓ | DataLoader with workers, persistent, prefetch 4 ✓ (`:104-107`); add `pin_memory=True` |
| `screen/detect.py` | ✓ | AdamW + OneCycle (`:344-345`); add `fused=True` | bf16 autocast ✓ (`:354`) | channels_last ✓ (`:335,352`); add `torch.compile` (fixed size) | DataLoader workers + pin_memory + persistent ✓ (`:341-343`): the reference pattern for A6 |
| `verifier/vtrain.py` | Pure Python linear heads; no GPU | — | — | — | Nothing to do |

### 6.2 How to verify each fix (no accuracy regressions)
- **A1/A2/A10:** log tok/s (or samples/s) and peak memory for 200 steps before and after on the same Kaggle GPU. Loss curves must overlap within noise for the first 1k steps.
- **A3/A4/A5/A9:** same final dev metric (the eval suite of each model) at ≥ equal throughput. Report peak memory (`torch.cuda.max_memory_allocated`, which `train_actor.py` already logs).
- **A7:** multi-query changes the effective sampling (pairs from the same screen share a batch). Compare unseen-app val accuracy at equal epochs.
- **A8/A11:** setup time and host RAM in the Kaggle log; byte-identical features (hash a sample) versus the streaming path.

---

## 7. Citations (verified unless marked)

**Data:**
- FineWeb/FineWeb-Edu 2406.17557
- DCLM 2406.11794
- DoReMi 2305.10429
- Data-constrained scaling 2305.16264
- TinyStories 2305.07759
- Cosmopedia https://huggingface.co/blog/cosmopedia
- Phi-1 2306.11644

**Small-model recipes and scaling:**
- SmolLM2 2502.02737
- SmolLM3 https://huggingface.co/blog/smollm3
- MobileLLM 2402.14905
- MiniCPM 2404.06395
- Qwen3 2505.09388
- Vocabulary scaling 2407.13623
- Chinchilla 2203.15556
- Beyond Chinchilla 2401.00448
- Over-training laws 2403.08540

**Optimisers and schedules:**
- Muon blog https://kellerjordan.github.io/posts/muon/
- Muon at scale 2502.16982
- muP 2203.03466
- WSD/cooldown 2405.18392
- Critical batch size 2410.21676
- Sequence-length warmup 2108.06084
- 8-bit optimizers 2110.02861
- GaLore 2403.03507
- Q-GaLore 2407.08296
- APOLLO 2412.05270
- ZeRO-Offload 2101.06840

**Distillation and pruning:**
- Hinton KD 1503.02531
- MiniLLM 2306.08543
- GKD 2306.13649
- DistiLLM 2402.03898
- Distilling step-by-step 2305.02301
- Distillation scaling laws 2502.08606
- Minitron 2407.14679 and 2408.11796
- Sheared-LLaMA 2310.06694

**Quantisation and inference:**
- LLM-QAT 2305.17888
- EfficientQAT 2407.11062
- ParetoQ 2502.02631
- llama.cpp imatrix https://github.com/ggml-org/llama.cpp/pull/4861
- GPTQ 2210.17323
- AWQ 2306.00978
- KIVI 2402.02750
- Speculative decoding 2211.17192
- EAGLE 2401.15077
- BitNet 2B4T 2504.12285
- QLoRA 2305.14314
- LoRA Learns Less 2405.09673
- LoRA+ 2402.12354
- DoRA 2402.09353
- PiSSA 2404.02948
- Liger 2410.10989
- Cut-CE 2411.09009

**Bigger models on small hardware:**
- Sparse Upcycling 2212.05055
- OLMoE 2409.02060
- G_stack 2405.15319
- Relaxed Recursive Transformers 2410.20672
- Recurrent depth 2502.05171
- llama.cpp MoE offload guide https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- Granite-3.1-1B-A400M (Apache-2.0) https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct
- Unsloth MoE VRAM figures https://unsloth.ai/docs/basics/faster-moe and the Qwen docs (third-party documentation)

**Vision and GUI:**
- ToMe 2210.09461
- FastV 2403.06764
- ShowUI 2411.17465
- GUI-KV 2510.00536
- ScreenSpot-Pro 2504.07981
- RegionFocus 2505.00684
- ZoomClick 2512.05941
- GUI-Cursor 2509.21552

**RL:**
- GRPO/DeepSeekMath 2402.03300
- DAPO 2503.14476
- Dr. GRPO 2503.20783
- GUI-R1 2504.10458
- UI-R1 2503.21620
- GUI-G1 2505.15810
- GUI-G² 2507.15846
- SE-GUI 2505.12370
- InfiGUI-R1 2504.14239
- GTA1 2507.05791

**Speech:**
- Fast Conformer 2305.05084
- SpecAugment 1904.08779
- TDT 2304.06795
- Distil-Whisper 2311.00430
- Moonshine 2410.15608
- BPE-size-for-CTC study: **not verified**

**Not verified:**
- whether `llama-imatrix` captures image-token activations for mtmd models;
- the Common Voice and MLS licence details;
- llama.cpp n-gram/lookup decoding speedups for JSON;
- QAT tooling that reproduces GGUF k-quant grids;
- Qwen3-30B-A3B tok/s on this box.
