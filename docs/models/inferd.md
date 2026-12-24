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

## Settings tried on the new click flow (inferd `--guess 10`)

| Change | n | Hit rate (baseline on the same screens) | Mean per click | Verdict |
|---|---|---|---|---|
| llama.cpp b13589 | 371 | 61.46% (60.92%) | -86 ms | safe, small |
| KV cache q4_0 | 371 | 61.19% (60.92%) | no change; 288 MiB less VRAM | safe alone |
| System prompt in its own message, kept in KV | 371 | 57.95% (60.92%), 6 / 17, p = 0.035 | -141 ms | rejected |
| Screenshot at most 1024 px | 371 | 58.76% (60.92%) | -708 ms | rejected: more than 1 point |
| `--image-min-tokens 640` | 741 | 60.86% (62.08%), 30 / 39 | -443 ms | rejected: more than 1 point |
| 640 tokens + b13589 + KV q4_0 | 741 | 57.89% (62.08%), 31 / 62, p = 0.002 | -469 ms | rejected |

Changes that look safe one at a time are not safe together: test the combination.

## Where the time goes

A plan call at 30 W: vision encode 434 ms, image prefill 560 ms, decode about 23 ms per token. The GPU was at its power
limit, not waiting for the engine. With plain llama.cpp b13589 (n = 5), raising the limit from 30 W to 55 W (cooling mode
Balanced) took decode at 2600 tokens of context from 41.8 to 74.3 tokens/s and a 2116-token prefill from 2193 to 3092
tokens/s. No custom GPU kernel was written: at 30 W none was likely to pay off.

`--guess` is exact in intent (the model's own choice always decides) but not bit-identical: on CPU the changed batch shape
moved close digit choices on 3 of 4 screens. Without it, chat answers matched llama-server on 4 of 4 with
log-probabilities within 0.0004.

## Limits

- groundcua-dev is the tuning set, so its hit rates are optimistic; the comparisons are paired.
- Single clicks are not tasks. In the Gym (40 train tasks), pass rates with and without the new flow were not
  significantly different.
