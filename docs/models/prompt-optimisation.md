# Prompt optimisation for Actor-lite (before fine-tuning)

Question: can a better system prompt make Actor-lite pick the right kind of first action (a setting, an app, an
action inside an app, a website: [intent-kinds.md](intent-kinds.md)) without making it worse at anything else?
`tools/bench/prompt_opt.py` searches for one automatically; the shipped prompt is replaced only if
`tools/bench/promotion_gate.py` approves on the held-out split.

**Result (2026-12-22): keep the current prompt, after two rounds.** Round 1's best candidate gains 3.4 points of kind
accuracy on the held-out split (significant) but loses 2.4 points of set-capability accuracy, past the gate's 1-point
limit. Round 2 (constrained, below) gains 3.75 points and loses 1.6: still past the limit. No OS PR was opened.

## What was searched

Candidates are the OS prompt (`ELEMENTS_SYSTEM`, 630 tokens) plus systematic edits, all deterministic:

| Edit | Variants |
|---|---|
| kind-decision rules block | `list` (bullet decision list), `never` (what `open_app` is NOT for), `ifthen`, `panel` (two sentences) |
| the "NEVER by clicking through settings panels" sentence | `panel` and `soft`: opening a settings page is not a change |
| few-shot block of contrasting requests, from the TRAIN split only | `contrast` 4 / 8 / 12 ("open the bluetooth settings" next to "turn bluetooth on", "open spotify" next to "skip this song", "open a new tab"), `random` 8 (control) |
| placement | after the identity, after the common rules, at the end |
| rule blocks written by a local model (Qwen3.5-4B, shown the current prompt's mistakes on TUNE rows) | 4 proposals |

Round 1 scores every single edit on a stratified 121-row part of DEV; round 2 scores the best of them, their
combinations and placements (11 candidates) on all 400 DEV rows. The winner is the best candidate within the token
budget (current + 450 tokens) that loses at most 1 point of set-capability or open_app-target accuracy on DEV.

Splits (train split only; the held-out split is not opened by `search` or `propose`): the train phrase templates are
cut by hash into DEV templates and POOL templates. DEV (400 rows, category mix kept) uses only DEV templates; the
few-shot examples and the TUNE rows (160) come only from POOL, so a candidate never shows a phrasing DEV uses.
`tests/test_prompt_opt.py` asserts this, and that no held-out id or text is in DEV, TUNE or POOL.

## Search results (DEV, 400 rows, kind accuracy / set-capability / open_app-target)

| Candidate | Tokens | Kind | Set cap. | App target |
|---|---:|---:|---:|---:|
| current prompt | 630 | 82.8 | 73.2 | 46.7 |
| `S:panel` | 651 | 82.8 | 74.5 | 50.5 |
| `K:panel@end` | 661 | 85.0 | 73.8 | 55.1 |
| `K:never@end` | 716 | 83.0 | 73.2 | 48.6 |
| `K:panel@after_head` | 661 | 82.8 | 74.5 | 52.3 |
| `K:panel@end` + `F:contrast4` | 797 | 84.2 | 75.8 | 56.1 |
| **`K:panel@end` + `F:contrast8`** (winner) | 921 | **85.8** | 74.5 | 67.3 |
| `S:panel` + `K:panel` + `F:contrast8` | 942 | 85.0 | 75.2 | 63.5 |
| `K:never` + `F:contrast8` | 976 | 85.8 | 75.2 | 65.4 |
| `K:llm0` + `F:contrast8` | 982 | 85.2 | 71.8 | 64.5 |
| `K:llm2` + `F:contrast8` | 985 | 85.2 | 73.2 | 67.3 |

On the 121-row screen the proposals alone (`K:llm0..3`) scored 81.8-85.1 against 85.1 for the current prompt: the
4B model's rule blocks did not help the 0.6B model. The winner beats the current prompt on DEV by +3.0 points
(17 wins, 5 losses, exact McNemar p = 0.017). Every candidate's per-request hits are in `search.json` / `dev/`
under the work folder.

## Held-out check (once): 1,200 requests, same server, runtime schema, CPU

| | Current | Winner | Change |
|---|---:|---:|---:|
| kind accuracy (**target**) | 76.8% | 80.2% | **+3.4 pts** (52 wins / 11 losses, p < 0.001) |
| set: capability (**guard**) | 63.9% | 61.6% | **-2.4 pts** (29 / 42, p = 0.15) |
| open_app: target (**guard**) | 43.8% | 59.2% | +15.4 pts (41 / 4, p < 0.001) |
| open_app kind | 61.7% | 73.8% | +12.1 |
| in_app kind / app | 42.7% / 19.8% | 47.6% / 22.9% | +4.9 / +3.1 |
| open_url kind / url | 94.2% / 79.2% | 95.0% / 80.8% | +0.8 / +1.7 |
| `open_app` misuse | 5.2% (62) | 4.8% (57) | -0.4 |

`promotion_gate.py --target kind ... --guard set_capability ... --guard open_app_target ...` exits 1:
`set_capability: dropped -2.36 pts (limit -1)`. The drop is not statistically significant, but "improve without
downgrading" is the rule, so the prompt stays. (The gate's reports are `final/gate.json` and per-request records in the
work folder; rerun with `intent_kinds_eval.py --prompt-file`.)

What the prompt can and cannot do: it fixes the settings-page confusion (`open_app` +12 points) and the app
target, but an in-app request is still answered with `set` (80 of 288) or `open_app` (48 of 288), and it
makes a few more capability mistakes, probably because 290 more tokens of examples dilute the settings catalog for a
0.6B model that was fine-tuned on the old prompt. A further gain on in-app requests needs the intent-kinds rows in the
Actor-lite training mix ([intent-kinds.md](intent-kinds.md#training-with-it)), not more prompt text.

## Round 2: constrained search

Round 1 lost set capability on the held-out split. Round 2 repeated the search with the constraint built in and the
catalog moved. Selection objective on DEV (same 400 rows): maximise kind accuracy **subject to** set-capability and
open_app-target accuracy no lower than the current prompt's on DEV (`--max-drop 0`), token budget at or below round 1's
winner (921). Candidates are the round-1 winner's pieces (the `K:panel` rule and the contrast examples) with the rule
and the examples placed BEFORE the settings catalog, so the catalog is the last text before the user turn; 4 or 6
examples with `set` contrasts weighted in (each a different capability; `F:cset4`, `F:cset6`; plain `F:contrast6` as the
control); and a one-line reminder, "For set, copy the capability id exactly from Settings: below." (`R:copy`). The
reminder next to 8 examples (934 tokens) is over the budget and was skipped.

| Candidate (DEV, 400 rows) | Tokens | Kind | Set cap. | App target | Eligible |
|---|---:|---:|---:|---:|---|
| current prompt | 630 | 82.8 | 73.2 | 46.7 | |
| round-1 winner (`K:panel@end` + `F:contrast8@end`) | 921 | 85.8 | 74.5 | 67.3 | yes |
| `K:panel@after_settings` + `F:contrast8@after_settings` | 921 | 85.8 | 73.2 | 67.3 | yes |
| **`K:panel@after_rules` + `F:contrast8@after_settings`** (winner) | 921 | **86.2** | 74.5 | 71.0 | yes |
| `K:panel@after_settings` + `F:contrast6` | 857 | 83.8 | 73.2 | 63.5 | yes |
| `K:panel@after_settings` + `F:cset6` | 854 | 83.2 | 79.2 | 57.0 | yes |
| `K:panel@after_rules` + `F:cset6@after_settings` | 854 | 84.0 | 79.9 | 60.8 | yes |
| `K:panel@after_settings` + `F:cset4` | 796 | 85.2 | 71.1 | 60.8 | no: set cap. -2.0 |
| `K:panel@after_settings` + `F:cset4` + `R:copy` | 809 | 85.2 | 73.2 | 62.6 | yes |
| `K:panel@after_settings` + `F:cset6` + `R:copy` | 867 | 83.2 | 80.5 | 60.8 | yes |
| `K:panel@after_settings` + `R:copy` (no examples) | 674 | 83.0 | 73.2 | 52.3 | yes |

(The rest are in `search.json` of the work folder.) The winner beats the current prompt on DEV by +3.5 points
(18 wins, 4 losses, p = 0.004) and the round-1 winner by 0.4 points, which is noise. Weighting `set` contrasts in
raises DEV set capability to 79-80%, but those prompts give up kind accuracy or app-target accuracy; moving the
catalog last changes little; the reminder adds nothing measurable.

**Held-out check (second use), 1,200 requests, the winner vs the current prompt:**

| | Current | Round-2 winner | Change |
|---|---:|---:|---:|
| kind accuracy (**target**) | 76.8% | 80.5% | **+3.75 pts** (56 wins / 11 losses, p < 0.001) |
| set: capability (**guard**) | 63.9% | 62.3% | **-1.63 pts** (24 / 33, p = 0.29) |
| open_app: target (**guard**) | 43.8% | 62.1% | +18.3 pts (48 / 4, p < 0.001) |
| in_app kind / app | 42.7% / 19.8% | 49.0% / 23.3% | +6.3 / +3.5 |
| open_url kind / url | 94.2% / 79.2% | 96.7% / 83.3% | +2.5 / +4.1 |
| `open_app` misuse | 5.2% (62) | 5.3% (64) | +0.2 |

`promotion_gate.py` (same target and guards, `--max-drop 1.0`) exits 1: `set_capability: dropped -1.63 pts (limit -1)`.
The prompt stays and no OS PR was opened.

**The held-out split has now been used twice for selection-stage decisions** (round 1's winner, then round 2 designed
after seeing round 1's held-out result and gated on it), so its numbers are slightly optimistic for any candidate
taken from this search, and a third look would not be an independent check. The DEV constraint did not predict the
held-out drop: round 1's winner had a DEV set capability 1.3 points above the current prompt, yet lost 2.4 points
held-out, so DEV (400 rows, train templates) is too small and too easy a proxy to guard a 1-point limit. The set
capability gap is a few requests (-9 net of 552); closing it needs more evidence than a prompt search on this data can
give, e.g. a larger DEV or training on the intent-kinds rows.

## Cost

The prompt grew from 630 to 921 tokens (+46%) in both rounds. Measured on one single-thread server on a busy machine (load 20-100
on 28 cores), 12 requests each, p50 per request:

| | Current | Winner |
|---|---:|---:|
| cold (whole prompt processed) | 20.2 s | 28.5 s (+41%) |
| warm (prompt cache holds the system prompt, as in the runtime) | 6.6 s | 7.3 s (+10%) |

The absolute times are not what a quiet 8-thread laptop gives; the ratio is the point. With the runtime's prompt cache
the longer prompt costs about a tenth more per request; without it, about two fifths.

## Running it

```bash
D=~/obuntu-models/intent-kinds; W=~/obuntu-models/prompt-opt/run1
python3 tools/bench/prompt_opt.py candidates --data $D                       # list the candidates, no model
python3 tools/bench/prompt_opt.py propose --data $D --work $W --proposer-gguf Q.gguf   # optional
python3 tools/bench/prompt_opt.py search  --data $D --work $W --proposals $W/proposals.json
python3 tools/bench/prompt_opt.py constrained --data $D --work $W2           # round 2: no drop in set capability / app target on DEV
python3 tools/bench/prompt_opt.py final   --data $D --work $W                # the held-out split, once; runs the gate
# any prompt through the eval, with per-request records for compare_runs.py / promotion_gate.py
python3 tools/bench/intent_kinds_eval.py --data $D --adapter actor --serve auto --prompt-file $W/best_prompt.json --out B.json
```

The servers are 8 one-thread `llama-server` units (CPU, `MemoryMax`, `MemorySwapMax=0`, `--cache-ram 0`, ports from
8197) behind a round-robin pool: on a loaded machine one 8-thread server stalled at every thread barrier (0.5-1.4 s
per generated token against 0.16 s with one thread). Run the driver itself as a `systemd-run --user` unit, behind
`~/obuntu-models/bin/cpu-turn` if other big CPU jobs may be running. Results are cached per prompt hash, so a restart
resumes. Replies are capped at 160 tokens (a valid action is ~25). Nothing generated is committed.

Limits: the requests are synthetic; DEV is easier than the held-out split (the current prompt scores 82.8% on DEV, 76.8%
held-out); 400 DEV rows cannot separate candidates closer than about 3 points, so the search ranks by kind accuracy and
leaves the claim to the held-out check; only the text-only actor was measured, and `ELEMENTS_SYSTEM` is also what the
cloud providers receive.
