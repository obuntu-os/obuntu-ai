# Model card: Obuntu S1 (System-1 router + voice intent)

Status: **v1 trained here; v2 and later are shipped and wired into voice, Pilot and the AI router** (feature `obuntu-model-router`, Experimental). The numbers below are for v1; later versions are published as `model-s1-vN` releases. Weights are not in git.

> **v4 (current, installed locally & release `model-s1-v4`):** Same 23.1 MB fused `QAttention` int8 MiniLM architecture and ~1 ms CPU speed, trained with three additions: (1) `intent-kinds` train split (`2,993` rows) + `3,205` strictly decontaminated synthetic colloquial paraphrases, disjoint lexical traps, in-app contrasts and multi-step chains (`tools/datasets/gen_s1_synth.py`, 0 overlap across 16,874 held-out texts); (2) 3-seed teacher ensemble soft-label distillation (`tools/training/s1_rlvr.py`); and (3) Stage-2 exact analytical RLVR (closed-form expected verifiable reward penalising `false_act`, `wrong_act` and `unsafe_misroutes` with a KL anchor), finished as a 50/50 same-basin soup of the 3-seed soup and born-again KD model (`blend-soup50-kd50`). Verified `300/300` exact route and intent match with AVX-VNNI hidden (`tools/bench/novnni/novnni.c`, max prob diff `0.0091`).
>
> Paired exact McNemar comparison against shipped `v3.1` (`2026-12-24`, `tools/training/scratch/eval_s1_sets.py`, `intent_kinds_eval.py`, `gen_voice_eval.py`):
>
> | Held-out set | n | v3.1 | **v4** | Delta | Paired w/l (McNemar p) |
> |---|---:|---:|---:|---:|---|
> | **6-set macro route acc** | 12,794 | 90.14% | **91.16%** | **+1.02** | pooled 286 / 240 (**p = 0.0497**) |
> | Obuntu test (route / intent) | 1,001 | 98.90% / 91.71% | 98.50% / **92.98%** | −0.40 / **+1.27** | route 1 / 5 (p = 0.22) |
> | Everyday phrasing (route / intent) | 70 | 77.14% / 62.50% | **81.43%** / **67.50%** | **+4.29 / +5.00** | route 5 / 2 (p = 0.45) |
> | SLURP test | 2,972 | 90.04% | **91.02%** | **+0.98** | 85 / 56 (**p = 0.018**) |
> | MASSIVE held-out | 2,360 | 89.53% | **90.72%** | **+1.19** | 71 / 43 (**p = 0.011**) |
> | HWU64 test | 995 | 92.96% | **93.27%** | +0.30 | 25 / 22 (p = 0.77) |
> | CLINC150 test | 5,396 | 92.25% | 92.01% | −0.24 | 99 / 112 (p = 0.41) |
> | 6-set bad auto-actions (`false_act` + `wrong_act`) | 12,794 | 50 + 64 = 114 | **54 + 49 = 103** | **−11** | 0 unsafe misroutes |
> | `intent-kinds` held-out (`kind_acc` / `open_app` misuse) | 1,200 | 22.1% / 1.2% (15) | **44.2% / 0.0% (0)** | **+22.1 / −15** | `in_app` 56.9→83.3%, `open_url` 6.7→95.8% |
> | `voice_test` lexical traps & chat (no false `act`) | 980 | 51.22% (478 false) | **88.47% (113 false)** | **+37.24** | 370 / 5 (**p = 1.6e-102**) |
>
> The same distillation + RLVR recipe on the 17.5 MB 100% from-scratch MIT encoder (`obuntu-enc` v6-KD soup) also improved `intent-kinds` (`39.2–42.9%`, 0.2–0.3% misuse) and cut `voice_test` false actions from ~478 to 277, reaching `90.06%` 6-set macro (`everyday` 80.0%, `fa=49`), but still trails MiniLM v4 on real public sets (`clinc150` 91.09%, `slurp` 89.67%), so MiniLM v4 ships.
>
> **From-scratch S1 v5 attempt (2026-12-25, not promoted):** Tested whether adding Stage-0 semantic geometry + 4-head distillation (`tools/training/scratch/distill_s1_scratch.py`, 3 epochs over 138,138 strictly decontaminated sentences: 100k FineWeb-Edu + train + 7,893 expanded synthetic traps/paraphrases; `kd_loss 3.91 -> 1.53`, `cos_loss 0.376 -> 0.167`, `331 s`), 3-seed soup + born-again hybrid KD, and balanced Stage-2 RLVR (`--rlvr-non-act-weight 3`) lets 17.5 MB `obuntu-enc` v1 (`1.46B` MLM tokens, 16k BPE, 6 fused `QAttention`) match shipped 23.1 MB `obuntu-s1-v4`. It improved `obuntu-enc` over its prior run (`voice_test` false actions `277 -> 233`, `intent-kinds` `39.2% -> 41.5–43.0%`), but still significantly trailed shipped `v4` on every metric (paired exact McNemar):
>
> | Candidate (17.5 MB vs 23.1 MB `v4`) | 6-set macro | Pooled 6-set (`n=12,794`) vs `v4` | 6-set `fa+wa` | `intent-kinds` (`n=1,200`) | `voice_test` (`n=980`) vs `v4` |
> |---|---:|---|---:|---:|---|
> | **Shipped `v4`** (23.1 MB) | **91.16%** | 92.09% | **103** (`54+49`) | **46.1%** (`0.2%` mis) | **88.47%** (113 false) |
> | Scratch `s7` | 90.21% | 90.82% (−1.27, 279/442, p=1.4e-9) | 148 (`76+72`) | 41.5% (`0.3%` mis) | 72.96% (265 false, p=9.8e-28) |
> | Scratch `soup` | 89.85% | 90.76% (−1.33, 263/433, p=1.2e-10) | 131 (`63+68`) | 41.5% (`0.3%` mis) | 76.22% (233 false, p=1.4e-18) |
> | Scratch `kd` | 89.47% | — | 137 (`57+80`) | 43.0% (`0.4%` mis) | 69.18% (302 false) |
> | Scratch `blend` | 90.12% | — | 140 (`61+79`) | 42.0% (`0.3%` mis) | 72.45% (270 false) |
>
> **Decision: keep `obuntu-s1-v4` shipped.** Saving 5.6 MB does not justify losing 1.0–1.3 pts on open-domain public sets and doubling lexical-trap misfires; closing that last gap would require far larger semantic pretraining of `obuntu-enc` rather than downstream distillation alone.
>
> **v3.1** is v3 with fused attention (`tools/training/fuse_int8_attention.py`): the same weights, exactly equal scores on 9,317 requests, 22-25% less time. Release `model-s1-v3.1`.
>
> **v3.** Adds the text of real public request datasets (SLURP, MASSIVE, HWU64, CLINC150, Snips; train/dev splits only) so S1 learns what is *not* a one-step command. Same int8 ONNX format, runner and slot code; install with `obuntu-model-fetch s1` (release `model-s1-v3`). Compared with v2 on identical held-out rows (exact-text overlap with training removed; gate 0.5; `tools/bench/s1_compare.py`):
>
> | Set | v2 route acc | v3 route acc | v2 wrong auto-actions | v3 wrong auto-actions |
> |---|---|---|---|---|
> | Obuntu held-out (1,019) | 98.5 % | 98.6 % | 1 | 1 |
> | Everyday phrasing (70, hand-written) | 81.4 % | 74.3 % | 0 | 1 |
> | SLURP test (2,972, real) | 18.0 % | **90.0 %** | 230 | 19 |
> | MASSIVE held-out (2,360, real) | 18.2 % | **89.5 %** | 189 | 16 |
> | HWU64 test (995, real) | 16.7 % | **93.0 %** | 92 | 2 |
> | CLINC150 test (5,396, real) | 25.3 % | **92.3 %** | 409 | 12 |
>
> (Wrong auto-action = a request that is not a one-step command which would still have been run as an action; several of v3's on SLURP are label noise, e.g. "turn off my wifi" is a real action. No confirm-class action is ever auto-run.) Everyday phrasing: v3 answers more of the commands (57% vs 30% of the 40 one-step requests) at the same precision; the route-accuracy dip comes from non-command requests it now hands to Pilot/AI instead of mislabelling. One resident process (`obuntu-s1 daemon`, ~70 MB) serves every caller: a new process asks it in ~1 ms instead of loading the model for ~400 ms. Thresholds: docs/models/cascade.md. The tables below are v1.


| | |
|---|---|
| What it does | Reads every typed or spoken request first and returns `route` (act / type / answer / describe / ground / pilot / escalate / stop), `perception` (none / atspi / vision; `needs_screen = perception != none`), `job` (for `ai.orchestrator.choose`) and, for `act`, one of 760 Obuntu actions. Slots (workspace number, volume, app, URL, query, theme…) are filled deterministically by `tools/training/s1_slots.py`. |
| Base | `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, **Apache-2.0** (22 M parameters, 6 layers). Mean pooling + 4 linear heads. |
| Training data | Synthetic only, generated from the repo (no personal data): `gen_actions.py` (menu, binds, CLI usage → 8,145 utterances with paraphrase/ASR-noise templates) + `gen_router.py` (dictation, questions, describe/ground/escalate/stop sets, 804 multi-step chains). 13,645 training rows after oversampling non-act rows ×6. Splits are by template family, so test phrasings are unseen templates. |
| Training | Full fine-tune, 8 epochs, AdamW + one-cycle, batch 64, on the NVIDIA RTX 2000 Ada (8 GB): **105 s**. `nice -n 19 ionice -c3`. |
| Files | `s1.int8.onnx` **23.2 MB** (dynamic int8), `s1.onnx` 91.6 MB (fp32), `tokenizer.json` 0.7 MB, `labels.json`. sha256 in `export.json`. |
| Latency | **p50 2.3 ms, p95 3.1 ms** per request on CPU (2 threads, onnxruntime 1.32, tokenisation included). RAM < 150 MB. |

## Evaluation (int8 ONNX, held-out test split, 1,002 rows)

| Confidence gate (act) | Route acc | Act precision (argv) | Act recall (argv) | Abstained |
|---|---|---|---|---|
| none | 98.4 % | 96.6 % | 97.6 % | 0 |
| **0.5 (recommended)** | 96.5 % | **98.8 %** | 97.3 % | 22 |
| 0.7 | 93.5 % | 99.6 % | 94.1 % | 56 |
| 0.9 | 88.5 % | 100 % | 88.3 % | 108 |

Per route (fp32, no gate): act 100 %, type 100 %, answer 100 %, describe 100 %, ground 100 %,
escalate 100 %, stop 100 %, **pilot 85.3 %** (unseen multi-step chains sometimes look like a single
action; the confidence gate catches most). Perception 98.4 %. Confirm-class actions predicted as a
safe action: **0**.

Obuntu eval set (`gen_eval.py`, balanced router items + intent test items), vs today's rules:

| | voice.router rules (today) | S1 int8 |
|---|---|---|
| Intent: exact argv | 1.7 % (covers 24 %) | **97.7 %** |
| Router: route | 46.9 % | **96.9 %** |

## Limits (honest)

- All data is templated. Real people phrase things differently; expect lower accuracy until real
  (opt-in) and LLM-paraphrased data are added. The numbers above measure generalisation to unseen
  templates, not to real speech.
- English only. ASR errors are simulated with a small mis-hearing list.
- Abstain (gate) must fall back to today's `voice.router` rules or ask the person; never guess.

## Plugging it in (next)

- Runtime: Rust `obuntu-s1` (crates `ort` + `tokenizers`), JSON line in → JSON line out, model from the
  `obuntu-model-router` package (download on demand, sha256 pinned).
- Voice: `voice.router.route(text, ctx, classify=s1)`; S1's `act` + argv replaces `quick_action()` when
  confidence ≥ 0.5; otherwise today's rules run unchanged.
- Pilot: before `pilot_loop.run_native_task()`, `act` → run the action (no loop), `ground` → single
  grounding step, `pilot` → loop; `needs_screen`/`perception` decide whether the first observation
  takes a screenshot.
- Escalation: `escalate` + `job` → `ai.orchestrator.choose(job)`.
- Every action still goes through Obuntu's safety classifier; `confirm`-class actions always show the
  approval card.
