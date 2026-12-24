# Decision model first, LLM second (the cascade) and the step verifier

Status: **Experimental** (feature `ai-cascade`). Code: `overlay/usr/local/lib/obuntu/ai/cascade.py`, `computer/verifier.py`, wiring in `computer/agent.py` and `computer/pilot_loop.py`. Calibration: `tools/bench/cascade_calibrate.py`.

## What happens to a request

1. **S1 reads it first** (~5 ms from the resident `obuntu-s1 daemon`): `route`, `perception` (none / accessibility tree / screenshot), `job`, and the top action guesses with probabilities.
2. **act**: route says act with p >= `act_min_route_p`, the intent has p >= `act_min_p`, the action is marked safe, every slot was understood, and the request does not sound multi-step -> run it. No LLM, no prompt tokens.
3. **hand_off**: anything else goes to the LLM planner/actor *with S1's reading* as one short line (about 40 tokens), e.g. `On-device pre-read (a small model, may be wrong; check the screen): looks like: needs several steps on the screen (97%); needs: the accessibility tree; closest Obuntu actions: Volume up or down (62%).` When S1 is at least `skip_image_min_p` sure the accessibility tree is enough, the first screenshot is skipped (a failed step still brings the picture).
4. **none**: S1 not installed or failing -> exactly the old behaviour.

Thresholds live in one place: `/usr/share/obuntu/ai/cascade.json` (calibrated, packaged), overridden by `~/.config/obuntu/cascade.json`; keys: `act_min_p` (reversible actions), `act_min_p_destructive`, `act_min_p_screen`, `act_min_route_p`, `hint_min_p`, `hint_max`, `route_hint_min_p`, `skip_image_min_p`, `enabled`, `verify`, `verify_finish`. `ai.cascade.stats()` (file `~/.local/state/obuntu/cascade-stats.json`) counts how often each branch ran and the prompt tokens saved.

## Calibration (held-out only)

`tools/bench/cascade_calibrate.py` picks `act_min_p` on **dev** data only (Obuntu `s1_dev` + the real-request dev split, texts that were in S1's training split removed): the smallest threshold with act precision >= 97% on the Obuntu dev set and <= 1% false-act on the real dev set. It then *reports* (never tunes on) the test sets. Result for S1 v3 with the single threshold: `act_min_p` = 0.70 (was 0.50); superseded by the per-tier calibration below (the table here is the single-threshold history).

| Test set (never used to choose) | gate | one-step requests answered alone | precision | non-commands run as actions |
|---|---|---|---|---|
| Obuntu held-out, 875 one-step | 0.50 -> 0.70 | 519 -> 513 | 95.6% -> 96.5% | 0 -> 0 of 144 |
| SLURP test, 54 | 0.50 -> 0.70 | 32 -> 29 | 93.8% -> 96.6% | 15 -> 14 of 2,918 |
| MASSIVE held-out, 44 | 0.50 -> 0.70 | 25 -> 22 | 92.0% -> 95.5% | 13 -> 12 of 2,316 |
| CLINC150 test, 72 | 0.50 -> 0.70 | 61 -> 59 | 100% -> 100% | 4 -> 4 of 5,324 |

So the higher gate gives up ~1% of the answered requests for ~1 point of precision. About 57% of Obuntu's own one-step commands are answered with no LLM at all; the other 43% are mostly near-duplicate actions (same words, several valid actions) that S1 abstains on and the LLM gets the top guesses for (the right action is among the hinted top three for 88% of the handed-off Obuntu one-step requests, 12-38% on the noisier real sets). The hand-off for requests that are not Obuntu commands carries only the route and perception.

**Not measured:** accuracy against an LLM-only baseline (running one costs real quota and is not done in tests), and real Pilot sessions end to end. The prompt-token saving is an estimate: an answered request avoids one LLM turn, about 900 prompt tokens plus 8-20 s on a subscription CLI backend or ~3 s on a local model.

## Risk tiers and the lexical-trap guard (Experimental, `ai-cascade`)

A wrong guess costs different amounts, so the act threshold is per **risk tier** (`ai.cascade.risk_tier`, decided from the action's own id/argv, never from the request text):

| Tier | What is in it | Threshold (calibrated on DEV) |
|---|---|---|
| reversible | volume, brightness, theme, open an app/URL/panel, media, toggles you can flip back | `act_min_p` = 0.93 |
| screen | screenshots and recordings, OCR, clipboard, dictation, remote control, Pilot controls | `act_min_p_screen` = 0.95 |
| destructive | close an app, lock, power, roll back / restore, wipe / clear, turn protection off | `act_min_p_destructive` = 0.97 |

The tier floor is the smallest threshold that met that tier's own targets on dev data (reversible: act precision >= 97%, <= 1% false acts on the real dev split, <= 1% on the voice traps/chat dev set; screen 98% / 0.5% / 0.5%; destructive 99% / 0.2% / 0%); screen and destructive then sit a fixed margin above it (+0.02, +0.04) as a **policy choice, not a fitted number**. A tier never acts below the reversible one. Everything is in `cascade.json`; `tools/bench/cascade_calibrate.py --voice-eval DIR --write ... --report docs/models/cascade-tiers.json` regenerates it (the report file has the whole dev grid per tier).

**The model is confidently wrong on negations and questions** (measured on our own trap set, before the guard: 35% of reversible-looking trap sentences ran an action, 8% screen, 1% destructive, 44.5% in all), and no threshold fixes that (it was impossible to reach 1% false acts at any threshold for the reversible tier). So `ai.cascade.trap_reason()` runs first, a small deterministic check for the grammar of "not a command now": negation ("don't ..."), a question about it ("how do I ...", "what does ..."), the past or reported speech ("he told me to ...", "yesterday ..."), a hypothetical ("if I ...", "what if ..."), talk about reading or learning it. A trapped sentence is never acted on alone; the LLM gets the request with a hint that it may not be a request. The guard blocks 6 of 875 real one-step commands (0.7%) in the Obuntu held-out set and 1 of 40 colloquial ones.

### Our own voice eval sets (`tools/datasets/gen_voice_eval.py`, never a public benchmark, never trained on)

Built from Obuntu's own held-out requests and hand-written wording; **dev and test use different wording templates** (the threshold is chosen on dev wording only, a test checks the two do not overlap). Generated to `/root/obuntu-models/voice-eval/` (not in git).

| Category | Test set | Before (single 0.70, no guard) | Now (tiers + guard) |
|---|---|---|---|
| Lexical traps ("don't turn the volume up", "how do I close firefox", "he told me to lock it") | 680 | **44.5% ran an action** (35.4% reversible, 8.2% screen, 0.9% destructive) | **0 of 680** |
| False desktop commands (chat that shares command words) | 69 | 2 of 69 (2.9%) | 1 of 69 (1.4%) |
| Obuntu held-out one-step commands answered alone | 875 | 426 reversible at 96.5% precision, 74 screen at 95.9%, 13 destructive at 100% | 411 at 97.3%, 68 at 100%, 7 at 100% (about 3% fewer answered alone, the rest go to the LLM with hints) |
| Everyday colloquial commands (83) | 40 act rows | 19 reversible alone, 1 wrong screen action | 16 alone, 0 wrong |
| Multi-turn follow-ups (`voice/followup.py`: "a bit more", "again", "undo that", "the other way") | 231 | not handled | repeat 78/90, reverse 63/63, not-a-follow-up 45/45, stale 9/9, no history 8/8, never after a risky action 16/16 |

Read the numbers with care: the trap, chat and follow-up wordings were written by the same people as the guard (dev and test differ, but not by an independent author), so real speech will score lower; the 12 follow-up misses are "a notch more" style wordings the resolver does not know. The next real test is replaying the owner's own utterances (needs the owner's recordings; not done).

**Multi-turn.** `voice/followup.py` remembers the last action the fast path ran (`S1.suggest`) and resolves a short whole-sentence follow-up within 90 s: repeat it (volume / brightness steps, next / previous track) or run its opposite (up/down, on/off, mute/unmute, play/pause, dark/light). Only reversible actions; anything that closes, locks, wipes or reads the screen is never repeated; extra words ("more bluetooth", "undo my taxes") are not follow-ups.

## The step verifier (what it does today, and the label schema for the learned one)

After every Pilot action `computer/verifier.py` compares the screen before and after from signals that cost nothing (window list, accessibility / Obuntu-UI element list, active window and URL, whether the typed text is on screen, whether a new dialog / error / sign-in window appeared) and answers `effect` (worked / no_effect / error), `blocker` (none / dialog / error_message / sign_in), `goal_done` (yes / no / unknown) with a confidence:

- `no_effect` with confidence (only when there is a readable tree) -> a one-line note to the LLM ("the last action changed nothing") and a picture on the next look.
- a dialog / error / sign-in appearing -> a note (never type credentials).
- the whole goal was "open X" / "go to X" and X is now in front -> the task ends without another LLM call.
- anything it cannot tell (thin accessibility tree, ambiguous change) -> confidence < 0.75 -> `ask_llm`: the LLM decides, as before.

**Learned verifier (trained, Experimental, optional).** `verifier.SCHEMA = "obuntu-verifier/1"`. `computer/verifier_model.py` (pure Python, no numpy, < 1 ms per call, off cleanly when `verifier-v1.json` is missing; looked up in `$OBUNTU_VERIFIER_MODEL`, `~/.local/share/obuntu/models/verifier/`, `/usr/share/obuntu/models/verifier/`; weights are not in git — install via `obuntu-model-fetch verifier` from [`model-verifier-v2`](https://github.com/obuntu-os/obuntu/releases/tag/model-verifier-v2), `4.6 KB` JSON) holds two L2-regularised linear heads on ~40 screen-diff features (windows / elements added or removed, with the ticking clock and CPU readouts masked, against the goal's words, app aliases such as browser, terminal, archive manager): `goal_done` and `step_worked`. Code: `tools/training/verifier/` (`vlabels.py` labels, `vtrain.py`, `veval.py`). Labels come only from Gym trajectories, no LLM data, no benchmark data: `goal_done` yes = final view of a checker-passed episode, no = the precheck view (checker failed there), earlier views, another task's view (mismatch, and same-family hard mismatch); `step_worked` yes = the step moved the view closer to the verified final view, no = no-op, undo, another task's change applied (wrong effect), another task's goal (wrong target). Train: 1,133 episodes in 14 families gave 209 observable ones (the other 924 are settings / files / text with nothing to see on screen: no model can judge those from the screen, they get no rows) -> goal_done 1,093 rows (209 yes), step_worked 1,050 rows (210 yes). Regularisation strength (`l2`), optional inverse-family-size weighting, Platt calibration, and decision thresholds come solely from Leave-One-Family-Out (LOFO) cross-validation with fold-local feature standardisation on train only (exact convex float64 L-BFGS).

Held-out families (Gym `eval`, 3 families with something to see, 43 observable episodes; never trained or tuned on):

| | rule verifier | learned v1 | **learned v2 (LOFO + L-BFGS)** |
|---|---|---|---|
| `goal_done`: AUC / acc@0.5 / ECE (`n=230`, 43 pos) | n/a | 0.9422 / 89.1% / 0.070 | **0.9557 / 90.9% / 0.066** (+0.0135 AUC) |
| `goal_done`: "done" answered, precision | 0 answered (open-only goals only) | **0 answered** at 0.99 | **0 answered** at 0.99 (p >= 0.7: 25 answered, 88% prec, 51% rec) |
| `step_worked`: AUC / acc@0.5 (`n=235`, 47 pos) | n/a | 0.9281 / 89.8% | **0.9387 / 93.2%** (+0.0106 AUC, 95% CI `[+0.0013, +0.0216]`) |
| `step_worked`: "worked" precision (20% base rate) | 21% on 219 answered (25% with ticker masked) | 0 answered at 0.99 | 10 answered at 0.96 (90% prec); p >= 0.7: 36 answered, 86% prec |
| `step_worked`: confident "no" (production head) | **0** (shell-style steps stay below confidence; undo / wrong-effect / wrong-target invisible) | 161 answered, 96.3% precise (155/188 negatives, 6 false alarms) | **153 answered, 98.0% precise** (150/188 negatives, **3 false alarms** — half the v1 false-alarm rate) |
| size & latency (pure Python, CPU) | < 0.1 ms | 5.3 KB, < 1 ms | **4.6 KB**, < 1 ms (drop-in `obuntu-verifier-model/1`) |

Decision: the learned `goal_done` head is **not wired** (a false "done" is the costly error and it cannot reach the precision a skipped check needs on this data; it stays in the file for future data). Only the confident **"no"** of `step_worked` (`p <= 0.17` in v2) is wired: `verifier.verdict(..., start=first_view)` adds `not_progress` and a note "the screen changed, but a small on-device check thinks the last action did not get closer to the goal" (and `ask_llm`), after the rules, never on observation-only actions, failed actions or blockers; `verify_model: false` in `cascade.json` turns it off. It never ends a task or skips an LLM call, it only adds a note. The rules also stopped counting the top bar's ticking CPU / clock readouts as "the screen changed" (they made "no effect" impossible to see on Obuntu's own UI).

Read with care: held-out is 3 families / 47 positive steps (wide intervals); the negatives are synthetic (made from the same episodes), the labelled steps are Gym shell commands rather than Pilot clicks (so the heads use no action features), and a false "no" on real GUI sessions is not measured. Next: collect Pilot (`source=agent`) trajectories with visible GUI steps and more observable families, then re-run `vlabels.py` / `vtrain.py` / `veval.py`.

## Speed numbers

See `docs/models/ai-latency.md`.
