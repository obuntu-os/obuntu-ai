# Actor 2B: distillation from Actor Pro 4B (2026-12-24 to 27)

**Status: nothing promoted.** v2 and v2.1 are clearly better on four of five public grounding benchmarks (v2.2 and v3 were
stopped before those), and every candidate fails a Pilot guard in `promotion_gate.py`. The shipped Actor 2B stays.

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
| v3 | The v2 SFT + KD + EMA mix, continued from the shipped adapter (r=16, lr 2e-5), no GRPO |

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
- v2.2 and v3 were stopped at the Pilot guards, so they have no scores here.

## Pilot guards (corrected scorer, see below)

| Suite (n) | Shipped | v2.1 | v2.2 | v3 | v3 wins / losses | p (v3) |
|---|---:|---:|---:|---:|---:|---:|
| obuntu-actor (300) | 87.00% | 87.00% | 86.67% | 87.67% | 5 / 3 | 0.73 |
| obuntu-native (300) | 90.33% | **88.00%** | **88.00%** | **88.67%** | 4 / 9 | 0.27 |
| public-elements (84) | 100% | **97.62%** | **98.81%** | 100% | 0 / 0 | 1.0 |
| public-native (84) | 71.43% | 66.67% | 71.43% | **70.24%** | 2 / 3 | 1.0 |
| gym-steps (201) | 70.15% | 71.64% | 73.63% | 74.63% | 10 / 1 | 0.012 |

Bold drops exceed the gate's 1-point limit. None is significant on its own (p >= 0.09). `public-native` was added as a
guard from v2.2 on; it was not one when v2.1 was gated.

## What went wrong

1. **The scorer rejected valid replies.** `eval_actor.py` cut the JSON at the first `}`, even inside a string, so
   `"say":"Clicking Slack (Flathub}"` counted as a miss although Pilot accepts it. It now uses Pilot's own
   `extract_json`. This raised the shipped model from 85.00% to 87.00% on obuntu-actor and v2.1 from 82.33% to 87.00%.
   The v2 guard failure on this suite (85.00% to 78.00%) was measured with the old scorer and was not re-run.
2. **The distillation mix unlearns one Obuntu habit; the cause is not known.** 8 of v3's 9 obuntu-native losses (and 7
   of v2.2's 10) are the search field of the Obuntu menu. The candidates click the magnifier icon to its left, which has
   no click handler; the shipped model clicks inside the field. The label is right and the miss is real. We first blamed
   starting from the raw base. v3 started from the shipped adapter and does the same, so that explanation is wrong.
   What v2, v2.1, v2.2 and v3 share is the training mix.

## Limits

- Four candidates have now been tried against the same guard suites, and their failures were inspected. A narrow pass
  by a later candidate is weaker evidence than a first-time pass.
- `public-elements` and `public-native` have 84 items, so a net loss of one item is 1.19 points and fails the 1-point limit.
- 300 obuntu-native items repeat the same few widgets, so one habit can move the score by more than 2 points.

## Next

No further candidate should be tried against these guards as they are: the failures are known, so fixing the one widget
would be training to the test. First build larger guard suites from new captures that nobody has inspected, then find
which rows in the mix pull text-field clicks towards the icon.
