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
