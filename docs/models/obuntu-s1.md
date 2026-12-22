# Model card: Obuntu S1 (System-1 router + voice intent)

Status: **v1 trained here; v2 and later are shipped and wired into voice, Pilot and the AI router** (feature `obuntu-model-router`, Experimental). The numbers below are for v1; later versions are published as `model-s1-vN` releases. Weights are not in git.

> **v3.1 (current)** is v3 with fused attention (`tools/training/fuse_int8_attention.py`): the same weights, exactly equal scores on 9,317 requests, 22-25% less time. Release `model-s1-v3.1`.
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
