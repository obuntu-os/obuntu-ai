# Actor Pro: paired OSWorld-G A/B (2026-12-21)

OSWorld-G (510 items, `.EVAL_ONLY`), 3-stage GroundCascade (`--crop-zoom 1024 --cascade-tight 512
--cascade-agree-thresh 0.03`). Same laptop GPU (RTX 2000 Ada, 30 W cap) and same llama.cpp build,
run back to back. Per-item records from `bench_industry.py`; paired exact McNemar from
`tools/bench/compare_runs.py`.

| Model (4B, English-pruned) | Size | Mean KLD vs own f16* | OSWorld-G | vs shipped: wins / losses | McNemar p |
|---|---|---|---|---|---|
| **GRPO v1, IQ4_XS (shipped)** | 2.10 GB | 0.310 | **68.82%** | — | — |
| GRPO v1, Q4_K_M + imatrix | 2.38 GB | 0.178 | 70.20% (+1.37) | 27 / 20 | 0.38 |
| GRPO v2, IQ4_XS + imatrix | 2.15 GB | — | 67.45% (−1.37) | 18 / 25 | 0.36 |
| GRPO v3 (rollouts at 1.35 MP, 4,000 rows), IQ4_XS + imatrix | 2.15 GB | — | 67.84% (−0.98) | 20 / 25 | 0.55 |

\* KL divergence on 40×512 tokens of held-out-app text; GRPO v1 IQ4_XS + imatrix scored 0.221 and 67.06%
OSWorld-G in a separate (unpaired) run.

The shipped model reproduced its earlier 69.02% within one item.

## Conclusions

- **Nothing beats the shipped model at this sample size.** Both candidates are within paired noise
  (p ≈ 0.37). Keep GRPO v1 IQ4_XS.
- **The imatrix's ~29–43% lower divergence did not turn into measurable grounding accuracy.** The
  imatrix still helps text-side fidelity (efficiency-roadmap backlog #1), but it is not a benchmark
  lever for the actor.
- **GRPO v2 (from v1; Dr. GRPO advantages, token-sum loss, KL 0, G=8, 240 steps on Jedi os_layout) did not
  help.** The likely cause is the one flagged in efficiency-roadmap §6.1: `grpo_ground.py` samples at
  `max_pixels=960*540` with a 1280 px thumbnail, while inference runs at ~1.35 MP. RL optimises a
  resolution the model is not used at. Next GRPO attempt: rollouts at the inference resolution
  (memory allows it with the PR #54/#58 changes), difficulty-filtered prompts (pass@G strictly between
  0 and 1), and more than 2,000 rows.
- **Use paired comparisons for every future actor change.** At n=510 an unpaired difference needs about
  4 points before it means anything.

## GRPO v3: inference resolution (same day)

GRPO v3 was GRPO v2 with one change: rollouts at the inference resolution (`--max-pixels 1350000 --thumb 1600`,
4,000 Jedi rows, G=6, 200 steps; PR #72). Training reward rose steadily (mean reward 0.84 → 1.08, pass@6 55% → 70%),
but OSWorld-G did not move (67.84%, 20 wins / 25 losses, p = 0.55).

**Conclusion: stop GRPO on Jedi `os_layout`.** Rising training reward with a flat benchmark means the policy is fitting
that dataset, not improving general grounding. Further RL needs in-distribution prompts (desktop screens like OSWorld's
apps, from the throwaway Gym VM or GroundCUA train apps), not more steps or a higher resolution on the same rows.

## GRPO v4: GroundCUA instructions and cascade crops (2026-12-22)

From the GRPO v1 adapter; 5,545 rows from `tools/datasets/groundcua_it.py` (81 apps, 40% 1024/512 px crops), G=6,
prompts whose rollouts all agree skipped, 4 informative prompts per update, 240 minutes. IQ4_XS + imatrix.

| Suite | Shipped (GRPO v1) | GRPO v4 | wins / losses | McNemar p |
|---|---:|---:|---:|---:|
| OSWorld-G (510) | 68.82% | 70.00% (+1.18) | 29 / 23 | 0.49 |
| groundcua-dev (741, six held-out apps) | 63.43% | **66.94%** (+3.51) | 45 / 19 | **0.0016** |

- **Not promoted:** the gate asks for a significant OSWorld-G gain.
- **First GRPO run here with a significant gain on unseen apps.** The dev set comes from the same source and instruction
  styles as the training rows, so it is an easier transfer than OSWorld-G.
- **Not isolated:** v4 was quantised with an imatrix and the shipped file was not. v1 with an imatrix still has to be
  scored on the dev set.
- **Most of the time was wasted:** about 80% of the prompts were unanimous, so 830 prompts gave about 41 updates.
  `tools/training/actor/filter_rows.py` now finds the informative prompts with cheap llama-server rollouts first.

### Follow-up checks (2026-12-22/23)

| Check | Result |
|---|---|
| Is v4's dev gain the imatrix? | No. v1 + imatrix scores 63.16% on groundcua-dev (shipped 63.43%, p = 0.87); v4 beats it by +3.78 pts (41 / 13, p = 0.0002). |
| UI-Vision (900 items) | Shipped 32.56% → v4 **36.89%** (81 / 42, p = 0.0006). Without the 20 screens that are near-duplicates of training screens: +4.43 pts at ≤ 4 bits (p = 0.0006). |
| Overlap effect on UI-Vision | The shipped model hits 65% of the 20 near-duplicate items and 31.8% of the rest, so the overlap adds about 0.7 pts to its published score. |

## GRPO v5: only the prompts v4 finds hard (2026-12-23)

From the v4 adapter. `filter_rows.py` sampled v4 (IQ4_XS, llama-server) 4 times on 4,715 new GroundCUA rows in
195 minutes: 2,926 always right, 1,141 always wrong, 648 kept. Training on the 648 (G=6, 4 informative prompts per
update) took 224 minutes for 66 updates; 59% of the prompts were still unanimous under the trainer's own sampling.

| Suite | Shipped | GRPO v5 | wins / losses | McNemar p |
|---|---:|---:|---:|---:|
| OSWorld-G (510) | 68.82% | 68.63% (−0.20) | 29 / 30 | 1.00 |
| groundcua-dev (741) | 63.43% | 66.53% (+3.10) | 54 / 31 | 0.017 |

- **Not promoted**, and no better than v4 on either suite.
- **Conclusion: GRPO on GroundCUA has stopped paying.** Its gains reach unseen GroundCUA apps and UI-Vision but not
  OSWorld-G, and more prompts of the same kind no longer add anything. A next RL run needs prompts that look like
  OSWorld-G's (from a different source), not more GroundCUA.

## Closer crop and voting for unsure answers (shipped model, 2026-12-23)

`bench_industry.py --micro/--vote` (PR #93): the lowest digit-token probability of an answer is its confidence. On
groundcua-dev the least confident 30% of answers are right 56–58% of the time, the rest 74%. Thresholds were set on the
dev set and applied once to OSWorld-G.

| Variant (groundcua-dev, 741) | Accuracy | vs no add-on |
|---|---:|---|
| none | 63.43% | |
| 256 px crop, least confident 30% | **64.78%** | 17 / 7, p = 0.064 |
| 256 px crop, least confident 50% | 64.51% | |
| 4-sample vote, least confident 30% | 62.62% | worse |
| 4-sample vote, least confident 50% | 62.21% | worse |

On OSWorld-G the 30% closer crop scored 68.63% against 67.65% for the same model without it in the same session
(14 / 9, p = 0.41): **not significant, not adopted.** Voting with temperature 0.7 samples makes answers worse.

**Run-to-run noise:** the shipped model scored 67.65% and 68.82% on OSWorld-G in two sessions with identical flags
(GPU kernels are not bit-exact). Single unpaired differences of about 1 point mean nothing; compare runs made in the same
session.

## A bigger base: plain GUI-Owl-1.5-8B (2026-12-23)

Would a larger base be worth fine-tuning? The test used GUI-Owl-1.5-8B-Instruct (MIT) with no fine-tuning, quantised
the same way as Actor Pro: IQ4_XS, 4.37 GB, plus a q8_0 mmproj. It ran with the same llama-server flags and the same
cascade (1024 px zoom, 512 px tight crop, agreement threshold 0.03). Our prompt format came from SFT on the 4B, but
the 8B still parsed 739 of 741 answers.

| Model (groundcua-dev, 741) | Accuracy | wins / losses vs shipped | McNemar p | Speed (same GPU) |
|---|---:|---|---:|---:|
| Shipped Actor Pro (4B, GRPO v1, IQ4_XS) | 63.43% | | | 0.41 img/s |
| Plain GUI-Owl-1.5-8B (IQ4_XS) | 62.08% | 61 / 71 | 0.43 | 0.23 img/s |
| GRPO v4 (4B), for reference | 66.94% | | 0.0016 | |

**Not pursued.**
- **No accuracy lead.** The untuned 8B is level with the shipped 4B within noise, and below what GRPO already gets out
  of the 4B.
- **Too slow and too big for the 8 GB RTX 2000 Ada.** It is about 1.8x slower per screen, and twice the 4B's
  weights would leave little room for the KV cache.

A fine-tuned 8B would have to beat GRPO v4 by enough to pay for that speed, and nothing here suggests it would. The
Hugging Face weights stay in `~/obuntu-models/base/GUI-Owl-1.5-8B` in case a later base generation changes this.

## GRPO v6: templated GNOME VM screens (2026-12-24)

From the shipped GRPO v1 adapter; 1,361 templated AT-SPI rows from 745 Ubuntu 24.04 GNOME VM screens
(`tools/datasets/gnome_vm/build_rows.py`, 40% cascade crops, `held_out_apps.py` excluded, 55 screens near eval
dropped), G=6, `--skip-unanimous`, 4 informative prompts per update, 240 minutes, Dr. GRPO (`--adv-scale none
--loss-agg token-sum --kl-beta 0`). Exported as English-pruned `IQ4_XS` + imatrix (2,053.9 MiB). Both candidate and
shipped were scored back-to-back in the same session (`v1-shipped-IQ4_XS-s6` vs `v6-gnome-IQ4_XS`).

| Suite | Shipped (GRPO v1) | GRPO v6 (GNOME VM) | wins / losses | McNemar p |
|---|---:|---:|---:|---:|
| OSWorld-G (510) | 67.65% | **69.22%** (+1.57) | 27 / 19 | 0.302 |
| groundcua-dev (741, six held-out apps) | 63.43% | 62.89% (−0.54) | 22 / 26 | 0.666 |

- **Not promoted:** OSWorld-G gain (+1.57 pts, p = 0.302) did not cross the significance gate.
- **Signal despite extreme sparsity:** 1,739 of 1,886 steps (**92.2%**) were skipped as unanimous because literal
  name templates ("Click the Bold button", "Press Recover Selected") are already solved by v1, leaving only **37
  optimizer updates** in 4 hours (and rows were unshuffled, grouped alphabetically by app). Even so, those 37 updates
  moved OSWorld-G +1.57 pts.
- **Root causes fixed for v7:**
  1. GTK4 buttons carry child `label` nodes with the same name, so naive screen-wide name counting dropped most
     interactive widgets in Settings, Files, Chrome, Calculator, and Text Editor, while including static `label`s and
     LibreOffice Document Recovery dialogs.
  2. Unshuffled app-grouped ordering caused per-app drift; literal templates did not test functional, icon, or spatial
     grounding.
  3. Starting from v1 instead of v4 left behind v4's +3.51 pts (`groundcua-dev`) and +4.33 pts (`UI-Vision`).
  4. Unfiltered rows wasted 92.2% of GPU rollout time; pre-filtering with `filter_rows.py` (`0 < pass@6 < 1`) removes
     both easy unanimous prompts and noisy zero-hit prompts before GRPO.

## GRPO v7: hard GNOME VM instructions (2026-12-26) — promoted

From the GRPO v4 adapter. `rewrite_rows.py` turned AT-SPI controls from the GNOME VM into 3,331 functional, intent, icon
and spatial instructions with a local Qwen3.5-4B. `filter_rows.py` sampled v4 six times per row: 1,911 always right,
1,003 always wrong, 417 kept. `mix_rows.py` added filtered GroundCUA rows: 578 rows (416 GNOME VM, 162 GroundCUA, 180 of
them cascade crops). G=6, 4 informative prompts per update, cosine LR, EMA 0.985, 240 minutes: 1,200 steps, 78 updates.

All five suites were scored in one session (Balanced mode, GPU limit 55-75 W) with the same mmproj and the same cascade.
`v7` is IQ4_XS **without** an imatrix.

| Suite | Shipped (GRPO v1) | GRPO v7 | wins / losses | McNemar p |
|---|---:|---:|---:|---:|
| OSWorld-G (510, target) | 68.04% | **71.37%** (+3.33) | 28 / 11 | **0.0095** |
| groundcua-dev (741, six held-out apps) | 63.43% | **65.86%** (+2.43) | 39 / 21 | **0.027** |
| UI-Vision (900) | 32.56% | **35.89%** (+3.33) | 59 / 29 | **0.0018** |
| ScreenSpot-v2 (1,272) | 91.43% | **93.24%** (+1.81) | 32 / 9 | **0.0004** |
| ScreenSpot-Pro (1,581, final check only) | 63.50% | **65.15%** (+1.64) | 93 / 67 | **0.048** |

v7 with an imatrix scored 70.98% on OSWorld-G (32 / 17, p = 0.044) and 65.59% on groundcua-dev (p = 0.068). The two
quants are level with each other (p = 0.86 on both suites).

- **Promoted:** `promotion_gate.py` passed, and ScreenSpot-Pro confirmed it afterwards.
- **Selection effect:** the no-imatrix file was picked from two on OSWorld-G. Doubling its p-value for that gives 0.019,
  still significant.
- **ScreenSpot-Pro is only just significant** (p = 0.048).
- **UI-Vision's spatial split did not move** (22.33% to 22.67%), although 250 of the training rows were spatial. The gain
  came from basic (40.0% to 43.7%) and functional (35.3% to 41.3%).
- **Not isolated:** v7 differs from v4 in its data, EMA and LR schedule, and the two were never scored in the same
  session. v4's own gains on groundcua-dev (+3.51) and UI-Vision (+4.33) were as large, so most of the gain there probably
  comes from v4.
- **OSWorld-G here is the 510-item set without the 54 refusals.** v7 has not been run with `--strict-official` (564
  items, full UI-Vision).
- **Size:** 2.17 GB against 2.10 GB, because the token embedding is Q6_K instead of Q4_K. The mmproj tensors are unchanged.
- **Live check:** groundcua-dev through the installed engine (obuntu-inferd behind `pilot-model serve`, Balanced, 60 W)
  scored 65.99% against 65.86% on llama-server (1 / 0), and +2.56 against shipped (40 / 21, p = 0.020). This covers
  pointing only. Multi-step Pilot tasks were not rerun with v7.
- **Release:** [`obuntu-os/obuntu-actor-pro-4b-GGUF`](https://huggingface.co/obuntu-os/obuntu-actor-pro-4b-GGUF) (GRPO v1
  is the tag `grpo-v1`). There is no GitHub Release copy: the file is over GitHub's 2 GiB limit.
