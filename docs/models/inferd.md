# obuntu-inferd: results

`tools/inferd` runs the vision actor (Actor Pro 4B, IQ4_XS + mmproj q8_0) in process on llama.cpp's libraries. This page
records what was measured, including what did not work. Laptop: RTX 2000 Ada 8 GB, other jobs running. Engines and settings
took turns in shards. **Unless noted, the GPU was capped at 30 W** (cooling mode Cool).

## Engine alone, benchmark prompt (OSWorld-G, n = 510)

The early-exit threshold (0.35) was fixed beforehand on groundcua-dev.

| Engine | Accuracy | vs llama-server: wins / losses | Mean per click |
|---|---|---|---|
| llama-server (aa16847d7) | 67.65% | - | 2886 ms |
| inferd, same libraries, early exit | 67.25% | 16 / 18, p = 0.86 | 1891 ms |
| inferd, llama.cpp b13589, early exit | 67.25% | 15 / 17, p = 0.86 | 1731 ms |

Without the early exit, inferd was 1.10x to 1.26x as fast as llama-server on 120 groundcua-dev screens.

## Through Obuntu's own client (groundcua-dev, n = 741, single clicks)

| Client and engine | Hit rate | Mean per click |
|---|---|---|
| Client as shipped, llama-server | 46.96% | 2855 ms |
| Client as shipped, inferd | 46.96% (2 / 2) | 2735 ms |
| New click flow, llama-server | 62.08% | 2953 ms |
| New click flow, inferd | 62.08% (0 / 0) | 2867 ms |
| New click flow, inferd `--guess 10` | 62.08% (2 / 2) | 2665 ms |

- **The prompt mattered far more than the engine.** The shipped client lost 15 points against the benchmark prompt: its
  planning caption drops the request ("the item right of View" becomes "Clicking view"), and the zoom only saw the caption.
- **New click flow** (obuntu branch `exp/pilot-click-goal-first`, not merged at the time of writing): screenshot before
  the instructions, a second question in the form the actor was trained on, the user's request kept for the zoom, and no
  zoom when that answer has a confidence of at least 0.35.
- **Side effect found in the Gym:** picture-first plans say "done" too early (24 of 40 tasks, 7 before). Asking the
  text-first plan to confirm "done" brought it to 11 of 40, against 7 for its own baseline (p = 0.34).
- **79-task Gym check (Balanced mode, on top of four harness fixes):** `train-C2gate` passed 21 / 79 (26.6%) against
  23 / 79 (29.1%) for `train-C1fix4` (5 wins / 7 losses, p = 0.77; `train-C1base` was 18 / 79). False "done" dropped to
  18 / 79 (22 in `C1fix4`, p = 0.45), and pure pointing tasks improved (`gen-pixel-switches` 3 / 3 vs 1 / 3), but
  picture-first planning regressed multi-step actions (failed `type` calls rose from 11 / 93 to 16 / 50; clicks with a
  visible pixel change were 66.2% vs 69.8%). `exp/pilot-click-goal-first` was not merged.

## Settings tried on the new click flow (inferd `--guess 10`)

At 30 W (Cool mode):

| Change | n | Hit rate (baseline on the same screens) | Mean per click | Verdict |
|---|---|---|---|---|
| llama.cpp b13589 | 371 | 61.46% (60.92%) | -86 ms | safe, small |
| KV cache q4_0 | 371 | 61.19% (60.92%) | no change; 288 MiB less VRAM | safe alone |
| System prompt in its own message, kept in KV | 371 | 57.95% (60.92%), 6 / 17, p = 0.035 | -141 ms | rejected |
| Screenshot at most 1024 px | 371 | 58.76% (60.92%) | -708 ms | rejected: more than 1 point |
| `--image-min-tokens 640` | 741 | 60.86% (62.08%), 30 / 39 | -443 ms | rejected: more than 1 point |
| 640 tokens + b13589 + KV q4_0 | 741 | 57.89% (62.08%), 31 / 62, p = 0.002 | -469 ms | rejected |

Changes that look safe one at a time are not safe together: test the combination.

In Balanced mode (55–75 W, GPU 70.6–72.5 °C across 6 interleaved shards, n = 741):

| Setup | Hit rate (vs `base60`, wins / losses) | Mean per click | Plan / point / zoom | VRAM | Verdict |
|---|---|---|---|---|---|
| `base60` (current libs, 1024 min tokens) | 62.08% (exact match to 30 W `base`) | 2155 ms (-512 ms vs 30 W) | 1370 / 208 / 993 ms | 3760 MiB | baseline |
| `hybrid` (640 main, ~1040 zoom) | 61.81% (-0.27 pt, 26 / 28, p = 0.89) | 2017 ms (-137 ± 40 ms) | 1123 / 207 / 989 ms | 3760 MiB | safe |
| `hybridnew` (`hybrid` + llama.cpp b13589) | 61.81% (-0.27 pt, 27 / 29, p = 0.89) | 1815 ms (-340 ± 36 ms) | 1017 / 200 / 817 ms | 3754 MiB | best speed within 1 pt |

In Balanced mode, updating llama.cpp to b13589 saved ~202 ms per click (more than double its 86 ms gain at 30 W) with no
accuracy drop. Note VRAM: `inferd` with 2 × 4096 q8_0 KV slots uses 3760 MiB vs 3430 MiB for `llama-server` (+330 MiB);
`--cache-type q4_0` brings `inferd` to 3472 MiB.

## Shipped click question (`obuntu #383`) + `inferd` screenshot cache (`obuntu-ai #151`) and `b13589` (`obuntu #390`)

Keeping Pilot's original text-first planning untouched and only adding the dedicated click question (with zoom skipped
when confidence >= 0.35) kept the single-click gain without the planning regressions:

- **Single clicks (`groundcua-dev`, n = 741, newer Pilot model):** 49.3% → **62.9%** (138 gained / 37 lost).
- **Gym train tasks (n = 79):** 27 (34%) → **33 (42%)** passed (11 / 5), false "done" 21 → **15**, mean 67 s → 63 s.
- **Gym held-back tasks (n = 39, 2 excluded for setup/screenshot errors under pre-set rule):** 9 → **11** passed (0 lost),
  false "done" 6 → **4**. Combined (n = 118): 36 → **44** passed, false "done" 27 → **19**. Merged in `obuntu #383`.

Because planning stays text-first while the click question is picture-first, `obuntu-ai #151` caches the screenshot's
vision encoding across calls with different text prefixes (bit-identical output). Combined with `llama.cpp b13589` in its
own folder (`obuntu #390`), keeping the full-detail screenshot (`--image-min-tokens 1024`):

- **Single-click speed (`groundcua-dev`, n = 186, Quiet 30 W, interleaved):**
  - `llama-server`: 60.2% hit rate, **4133 ms** mean (plan 1937 / point 1501 / zoom 1403 ms).
  - `inferd` (previous libs + `#151`): 59.1% (1 / 3, p = 0.62), **3252 ms** (-881 ± 96 ms).
  - `inferd` (`b13589` + `#151`, full-detail): **59.7%** (1 / 2, p = 1.0), **2791 ms** (**-1343 ± 66 ms, -32.5%**; plan 1434 / point 745 / zoom 1182 ms).
- **79-task Gym parity (`inferd` vs `llama-server`, same `#383` OS code, Quiet 30 W, 0 left out):**
  - Lighter main screenshot (`--image-min-tokens 640`): 30 / 79 vs 32 / 79, mean 72 s vs 92 s, but dropped `gen-files-mkdir`
    (2 → 0) and `gen-social-profile` (2 → 0) by misreading small menu/button text; **rejected**.
  - Full-detail (`--image-min-tokens 1024`, merged in `obuntu #390`): **33 / 79 (41.8%) vs 32 / 79 (40.5%)** passed (7 / 6,
    p = 1.0), false "done" 20 vs 19 (p = 1.0), offline 0 vs 0; both `gen-files-mkdir` (2 / 4) and `gen-social-profile`
    (2 / 4) recovered. Median think time dropped from **4249 ms to 2538 ms (-40%)**; mean wall-clock task time dropped from
    **92.0 s to 79.9 s (-13.2%)** at identical 8.4 steps/task.

## Where the time goes

A plan call at 30 W: vision encode 434 ms, image prefill 560 ms, decode about 23 ms per token. The GPU was at its power
limit, not waiting for the engine. Full Balanced-mode profile (58 W avg, empty GPU, `llama.cpp b13589`, `-ngl 99`, flash
attention, KV q8_0, batch 2048 / ubatch 512, 4 threads, `llama-bench` n = 5):

| Actor Pro 4B | IQ4_XS (shipped, 2.10 GB) | Q4_K_S (2.26 GB) | Q4_K_M (2.38 GB) |
|---|---|---|---|
| Decode, empty context | **95.0 t/s** | 80.4 t/s | 73.4 t/s |
| Decode at 1800 context | **82.8 t/s (12.1 ms)** | 71.1 t/s | 65.1 t/s |
| Prefill 512 | **3900 t/s** | 3471 t/s | 3421 t/s |
| Prefill 1065 | **3666 t/s (0.29 s)** | 3374 t/s | 3101 t/s |

- Decode at 12.1 ms/token (~174 GB/s of weight reads, ~68% of the card's 256 GB/s peak) is near the practical ceiling for
  memory-bound decode, leaving little engine overhead to remove.
- IQ4_XS is the fastest on every row (15–21% faster decode, 8–15% faster prefill) and smallest; keep it.
- Moving `token_embd` to CUDA0 (`-ot token_embd=CUDA0`) made no difference (77.7 vs 78.0 t/s).
- No custom GPU kernel was written: at 30 W the GPU is power-capped, and at 58 W decode already hits ~68% of peak VRAM bandwidth.

`--guess` is exact in intent (the model's own choice always decides) but not bit-identical: on CPU the changed batch shape
moved close digit choices on 3 of 4 screens. Without it, chat answers matched llama-server on 4 of 4 with
log-probabilities within 0.0004.

## Limits

- groundcua-dev is the tuning set, so its hit rates are optimistic; the comparisons are paired.
- Single clicks are not tasks. In the Gym (40 train tasks), pass rates with and without the new flow were not
  significantly different.
