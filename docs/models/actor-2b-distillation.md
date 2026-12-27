# Actor 2B: distillation from Actor Pro 4B (2026-12-24 to 27)

**Status: nothing promoted.** Every candidate is clearly better on the public grounding benchmarks, and every
candidate fails a Pilot guard in `promotion_gate.py`. The shipped Actor 2B stays.

All runs: `Q5_K_M`, 1,109.8 MiB (the shipped size), RTX 2000 Ada laptop GPU, `balanced` profile, 60 W limit. Candidate
and shipped model were scored back to back in the same session with the 3-stage GroundCascade; p is the paired exact
McNemar test. The shipped column here is higher than the published 2-stage-zoom numbers in `README.md` for most
suites because the cascade differs, so do not subtract one from the other.

## Candidates

| Name | Recipe |
|---|---|
| v2 | Raw GUI-Owl-1.5-2B, LoRA r=32: SFT + top-16 coordinate KD (1,429 KD rows of 9,000) + EMA, then 119 GRPO updates |
| v2.1 | v2, then a 2,673-row polish on Pilot JSON prompts with KD replay |
| v2.2 | Exact 50/50 weight-update blend of v2.1 and the shipped adapter (`interpolate_lora.py --space delta`) |

## Grounding benchmarks

| Suite (n) | Shipped | v2 | v2.1 | v2.1 wins / losses | p (v2.1) |
|---|---:|---:|---:|---:|---:|
| GroundCUA-dev, unseen apps (741) | 53.98% | 64.24% | 64.10% | 102 / 27 | < 0.0001 |
| UI-Vision (900) | 25.11% | 31.67% | 29.89% | 93 / 50 | 0.0004 |
| ScreenSpot-Pro (1,581) | 56.10% | 59.84% | 58.70% | 156 / 115 | 0.015 |
| ScreenSpot-v2 (1,272) | 87.89% | 90.41% | 90.41% | 60 / 28 | 0.0008 |
| OSWorld-G (510) | 62.75% | 63.14% | 63.73% | 39 / 34 | 0.64 (noise) |

- OSWorld-G used the older, looser polygon scoring (before #133). Do not compare it with strict scores.
- UI-Vision: the shipped model left 76 answers unparsed in this run, v2 and v2.1 none. Part of that gain is format.
- v2.2 was stopped at the Pilot guards, so it has no scores here.

## Pilot guards (corrected scorer, see below)

| Suite (n) | Shipped | v2.1 | v2.2 |
|---|---:|---:|---:|
| obuntu-actor (300) | 87.00% | 87.00% | 86.67% |
| obuntu-native (300) | 90.33% | **88.00%** | **88.00%** |
| public-elements (84) | 100% | **97.62%** | **98.81%** |
| public-native (84) | 71.43% | 66.67% | 71.43% |
| gym-steps (201) | 70.15% | 71.64% | 73.63% |

Bold drops exceed the gate's 1-point limit. None is significant on its own (p >= 0.09). `public-native` was added as a
guard for v2.2; it was not one when v2.1 was gated.

## What went wrong

1. **The scorer rejected valid replies.** `eval_actor.py` cut the JSON at the first `}`, even inside a string, so
   `"say":"Clicking Slack (Flathub}"` counted as a miss although Pilot accepts it. It now uses Pilot's own
   `extract_json`. This raised the shipped model from 85.00% to 87.00% on obuntu-actor and v2.1 from 82.33% to 87.00%.
   The v2 guard failure on this suite (85.00% to 78.00%) was measured with the old scorer and was not re-run.
2. **Training started from the raw base, not from the shipped adapter.** 7 of v2.2's 10 obuntu-native losses are one
   widget, the search field of the Obuntu menu: the shipped model clicks inside it, the candidates click the icon to
   its left. Averaging the weights did not bring the behaviour back.

## Limits

- Three candidates have now been tried against the same guard suites, and their failures were inspected. A narrow pass
  by a later candidate is weaker evidence than a first-time pass.
- `public-elements` has 84 items, so one miss is 1.19 points: the 1-point limit allows no miss at all there.
- 300 obuntu-native items repeat the same few widgets, so one habit can move the score by more than 2 points.

## Next

v3 trains on the same SFT + KD mix, continued from the shipped adapter (r=16, lr 2e-5) and without GRPO. The recipe and
the gate were fixed before the run.
