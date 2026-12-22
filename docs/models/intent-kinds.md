# Intent kinds: a setting, an app, a website, or an action inside an app

People reported that Obuntu "can't find an app for that" when they asked for a setting or for something inside
an app that was already open. The Pilot audit log shows what the models did: `{"action":"open_app","say":"Opening
settings"}` with no target, and `open_app` for things that are not apps ("dark mode", "bluetooth", "skip this
song", "new tab", "reply to that email", "mute the call").

The runtime now recovers what it can (obuntu-os/obuntu#173). This page is about the models: a dataset that teaches
the difference, and an eval that measures it on phrasings the training split never uses.

## The four kinds

| Kind | First action | Examples | Train | Held-out |
|---|---|---|---:|---:|
| `set` | `{"action":"set","capability":<Agent API id>,"value":...}` | "go dark", "volume to 40", "it's too loud", "hold my notifications", "make firefox my default browser" | 2,760 | 552 |
| `open_app` | `{"action":"open_app","target":...}` | "open firefox", "launch the file manager", "pull up my inbox", and settings panels: "open the bluetooth settings" | 1,200 | 240 |
| `in_app` | `{"action":"focus_window","target":<app>}`, then the step in that app. When the app already has focus, the step comes first. Never `open_app` | "skip this song", "open a new tab", "reply to that email", "mute the call" | 1,440 | 288 |
| `open_url` | `{"action":"open_url","text":"https://..."}` | "go to bbc.co.uk", "open github.com in firefox" | 600 | 120 |

`set` covers all 39 settable capabilities of the Agent API registry (`system/agent_api.py`) with their real ids and
value types: on/off, numbers (absolute, `+10` / `-10`, maximum), enums, and free values (theme names, time zones,
saved VPN names, desktop ids).

Hard negatives sit next to each other in both splits:

- "open the bluetooth settings" is an `open_app`; "turn bluetooth on" is a `set`.
- "open spotify" is an `open_app` (Spotify is not running); "skip this song in spotify" is `in_app` (it is).
- "open a new tab" and "open the command palette" are `in_app`, despite the verb.
- "don't open settings, just turn off bluetooth" is a `set`; "don't change anything, just open the wifi settings" is
  an `open_app`.
- "mute the call" is `in_app`; "mute" is `audio.mute`; "mute my mic" is `audio.mic_mute`.

Phrasing varies: British and American wording, "can you ...", questions, typos, dictated speech (no punctuation,
fillers, spelled-out numbers, "blue tooth", "bbc dot co dot uk"), bare statements ("it's too loud") and negations.
Every row also carries the screen it was asked on (open windows, focused window, current settings), so a request
is never already true and an in-app request always has its app open.

## Splits and decontamination

```bash
python3 tools/datasets/gen_intent_kinds.py --out ~/obuntu-models/intent-kinds     # seed 7: 6,000 train + 1,200 held-out
```

- The two splits use **disjoint phrase templates** (`tools/datasets/intent_kinds_lexicon.py`: every phrase list is a
  train / held-out pair; openers and closers are disjoint too). No held-out template is a re-ordering of a train
  template.
- A train row whose text equals, or nearly equals (token Jaccard >= 0.8), a held-out text is dropped.
- The held-out split also has apps, websites and values that the train split never mentions (`"novel": true`: Krita,
  VLC, arxiv.org, the Toronto time zone ...). The six public-validation apps of the actor
  (`actor_data.HELD_OUT_APPS`) never appear in the train split.
- `DIR/heldout/` holds both marker files the repo's guards look for (`EVAL_ONLY`, `.EVAL_ONLY`) and every held-out
  row has `"EVAL_ONLY": true`. `tools/datasets/decontam.py check --train DIR/train/intent_kinds_train.jsonl --eval
  DIR/heldout` exits 0.
- Generated files are never committed.

## Eval

```bash
D=~/obuntu-models/intent-kinds
python3 tools/bench/intent_kinds_eval.py --data $D --adapter actor --serve auto --out actor-lite.json
python3 tools/bench/intent_kinds_eval.py --data $D --adapter s2    --serve auto --out s2.json
python3 tools/bench/intent_kinds_eval.py --data $D --adapter s1 --s1-dir ~/.local/share/obuntu/models/s1 --out s1.json
```

`--serve` starts `llama-server` as a transient systemd user unit with `MemoryMax` and `MemorySwapMax=0`, on its own
port, CPU only unless `--gpu-layers` is given (then it holds `~/obuntu-models/gpu.lock`). `--raw-out` keeps every
reply; `--from-raw` scores them again without the model.

Each model is asked the way the runtime asks it and scored on the first thing it does:

| Model | Asked like | Its answer | What counts |
|---|---|---|---|
| Actor-lite (also any Pilot JSON actor) | `TextOnlyPlanner`: `ELEMENTS_SYSTEM`, goal + screen block, the runtime JSON schema | one action | the action itself |
| S2 | `planner.make_plan`: `SYSTEM_PROMPT`, `Goal: ...`, `PLAN_SCHEMA` | a plan | its first step: a command that opens something is `open_app` / `open_url`, a command that names a setting is `set`, a gui step is `in_app` |
| S1 | `obuntu-s1`: route + one of ~760 OS actions | route, action id | S1 has no `set` head. Its actions are mapped by what they run (`wpctl set-volume` is `audio.volume`). Handing an in-app request to Pilot is the right answer; below `--min-p` it abstains, as the runtime does |

Metrics: `kind_acc` (right kind), `capability_acc` and `value_acc` for `set`, `target_acc` for `open_app`, `app_acc`
for `in_app`, `url_acc`, and **`open_app` misuse**: the share of all requests answered with `open_app` for a
setting, `open_app` for an in-app action, or `open_app` without a target. Each is also broken down by category and
by tag (typos, dictation, negations, hard negatives, unseen apps), with a confusion table.

## Baseline: the shipped models (2026-12-21)

Held-out split, seed 7, 1,200 requests. Prompts and schemas from `obuntu-os/obuntu` master (after #173). Models:
`obuntu-actor-lite-Q4_K_M.gguf` and `obuntu-s2-Q4_K_M.gguf` through `llama-server` (temperature 0, thinking off),
`s1.int8.onnx` on CPU. "Runtime schema" is how the OS asks today; the other rows are diagnostics.

| Model, decoding | kind_acc | `open_app` misuse | no target | on a setting | on an in-app action |
|---|---:|---:|---:|---:|---:|
| Actor-lite, runtime schema | 64.2% | **17.6%** (211) | 211 | 0 | 0 |
| Actor-lite, schema in trained key order | 76.9% | **5.2%** (63) | 0 | 10 | 53 |
| Actor-lite, no schema | 76.2% | **4.9%** (59) | 0 | 9 | 50 |
| S2, runtime schema | 63.0% | **4.0%** (48) | 0 | 30 | 18 |
| S2, no schema | 64.8% | **3.2%** (38) | 0 | 21 | 17 |
| S1, min-p 0.5 | 14.0% | **0.0%** (0) | 0 | 0 | 0 |

| Model, decoding | `set` kind / capability / value | `open_app` kind / target | `in_app` kind / app | `open_url` kind / url |
|---|---:|---:|---:|---:|
| Actor-lite, runtime schema | 97.3% / 15.4% / 10.7% | 0.0% / 0.0% | 42.0% / 18.8% | 94.2% / 0.0% |
| Actor-lite, schema in trained key order | 97.3% / 62.9% / 45.5% | 62.1% / 44.2% | 43.1% / 19.8% | 94.2% / 80.8% |
| Actor-lite, no schema | 96.9% / 62.7% / 44.9% | 61.3% / 43.3% | 41.7% / 18.8% | 94.2% / 80.0% |
| S2, runtime schema | 48.2% / 35.5% / – | 79.2% / 73.3% | 77.8% / 57.3% | 63.3% / 62.5% |
| S2, no schema | 50.5% / 37.7% / – | 76.2% / 72.1% | 79.2% / 55.6% | 72.5% / 72.5% |
| S1, min-p 0.5 | 6.5% / 6.2% / – | 2.5% / 2.1% | 42.7% / – | 2.5% / 2.5% |

kind_acc / `open_app` misuse on the harder slices:

| Slice (n) | Actor-lite (runtime schema) | Actor-lite (no schema) | S2 (runtime schema) |
|---|---:|---:|---:|
| all hard negatives (222) | 41.0% / 19.8% | 47.8% / 11.7% | 63.5% / 7.7% |
| "open the X settings" (83) | 0.0% / 21.7% | 19.3% / 0.0% | 75.9% / 0.0% |
| "open ..." that is a setting or in-app (60) | 35.0% / 43.3% | 33.3% / 43.3% | 50.0% / 25.0% |
| negations (49) | 81.6% / 10.2% | 85.7% / 6.1% | 53.1% / 8.2% |
| dictated (224) | 63.4% / 17.0% | 72.3% / 6.2% | 69.6% / 4.9% |
| typos (151) | 62.9% / 12.6% | 72.2% / 3.3% | 51.7% / 4.6% |
| bare statements (176) | 71.6% / 18.2% | 84.7% / 4.0% | 60.8% / 1.1% |
| unseen apps, sites, values (87) | 57.5% / 21.8% | 73.6% / 6.9% | 62.1% / 3.5% |

What the numbers say:

1. **Actor-lite loses its arguments under the runtime schema.** All 211 `open_app` answers came without a target,
   `set` kept its capability in 15.4% of cases and `open_url` never kept its URL. `jsonplan.action_schema` requires
   `action` and `say`; llama.cpp turns a schema into a grammar that writes the required keys first, so `say` has to
   come second. The actors were trained to write `say` last, so they close the object right after it. With the
   same schema in the trained key order and only `action` required (`--schema say-last`), the missing targets go
   from 211 to 0, capability accuracy from 15.4% to 62.9% and URL accuracy from 0% to 80.8%: the same as with no
   schema at all. That is a change in the OS (`action_schema`), not in the weights. The caption rescue of #173
   would recover 173 of the 211 targets; nothing recovers a lost capability or URL.
2. **Without that effect Actor-lite still mixes the kinds up.** It answers "open the X settings" with a `set` (kind
   accuracy 19.3% on that slice), answers an in-app request with `set` (86 of 288) or `open_app` (50 of 288), and
   names the right capability for 62.7% of settings requests.
3. **S2 plans a settings change as clicking through Settings.** 216 of 552 settings requests became a gui step
   ("In Settings, ..."), which the planner prompt rules out; 35.5% were a command that names the right setting.
   Its `open_app` misuse is 4.0% ("open the dock", "open a new tab" as an app launch).
4. **S1 does not make the mistake, because it steps aside.** At its 0.5 threshold it never answered a setting or an
   in-app request with `os.open_app`. It handled 6.5% of the settings requests itself and passed the rest on: 557
   of the 1,200 requests below the threshold, 235 to `escalate`, 282 to Pilot. These phrasings are far from its
   training templates.

Limits: the requests are synthetic. The held-out templates are disjoint from the train templates but were written
the same way, so real requests will be harder. S2 is scored on single requests without a screen; at runtime a
one-action goal usually skips the planner (`planner.needs_plan`). The vision actors (Actor, Actor Pro) are not
measured here: they need screenshots. The audit-log failures came from that path, where no schema is sent, so
the missing target there is the model's own.

## S2 r6: retrained with it (2026-12-22)

S2 r6 is the r5 recipe on the same mix plus 599 train-split intent-kinds rows. It passed
`tools/bench/promotion_gate.py` and replaces the shipped S2 (r5). Same held-out split (1,200 requests), runtime
schema, `Q4_K_M` GGUF. The r5 replies are the baseline run above (GPU decoding); r6 was decoded on CPU.

| | r5 | r6 |
|---|---:|---:|
| kind_acc | 63.0% | **87.2%** |
| `set` kind / capability | 48.2% / 35.5% | **81.5% / 75.5%** |
| settings requests planned as a gui step (of 552) | 216 | **36** |
| `open_app` kind | 79.2% | **96.2%** |
| `in_app` kind | 77.8% | **85.8%** |
| `open_url` kind | 63.3% | **98.3%** |
| `open_app` misuse | 4.0% (48) | 4.7% (56), not significant (p = 0.42) |

On the 400 real held-out tasks and the 25 hand goals (`eval_s2.py` scoring, both `Q4_K_M` files through
`llama-server`, no grammar):

| | r5 | r6 |
|---|---:|---:|
| `ask_ok`, 400 real | 99.00% | 98.75% |
| `sensitive`, 400 real | 96.50% | **95.50%** |
| `kind_seq`, 400 real | 83.50% | 84.50% |
| `hand_pass`, 25 goals | 96% | 96% |

What got worse:

- **`sensitive` lost 4 of 400 real tasks** (p = 0.125, exactly the gate's 1-point limit). In all four r6 copied a
  long multi-part request (it asks to delete or share something) into one unflagged gui step. The flag holds a
  step while the person is still speaking; Pilot's per-click confirmation does not depend on it, but that
  confirmation has no "share" pattern.
- On the synthetic test split (bf16 adapter, 200 goals) `kind_seq` fell from 76.5% to 64.0% and `sens_seq` from
  77.5% to 68.0%.
- `open_app` for an in-app action went from 18 to 31 answers.

## Training with it

All three are opt-in; without the flag the mixes are unchanged. Each builder also adds `DIR/heldout` to its
decontamination sources.

```bash
D=~/obuntu-models/intent-kinds

# Actor-lite (Kaggle): upload $D/train/intent_kinds_actor.jsonl next to train_text_actor.jsonl
OBUNTU_INTENT_KINDS_WEIGHT=1.0 python3 tools/kaggle/actor_text_lite_train.py

# Actor (vision) mix
python3 tools/training/actor/actor_data.py build --out ~/obuntu-models/actor-v04/data --intent-kinds $D --intent-kinds-n 1500

# S2: reweight the existing mix
python3 tools/training/build_s2_mix.py --raw /root/obuntu-models/s2-raw --gen /root/obuntu-models/s2-data \
    --from-mix ~/obuntu-models/s2-mix5/train.jsonl --out ~/obuntu-models/s2-mix6 --intent-kinds $D --n-intent-kinds 600

# S1: router rows where S1 has a label (in-app actions go to Pilot, never os.open_app)
python3 tools/training/scratch/train_s1_scratch.py --data /root/obuntu-models/s1v3-data --out ~/obuntu-models/s1-scratch-v6 \
    --intent-kinds $D --intent-kinds-weight 1
```

After a retrain, run the eval again on the same held-out split and keep the usual gates: `eval_s2.py` (hand goals,
`ask_ok`), the actor's `gym-steps` and `public-elements`, and `tools/bench/s1_compare.py` for S1.

## Actor-lite retrained with intent kinds (2026-12-22): not promoted

The Qwen3-0.6B LoRA was retrained with the intent-kinds rows (`OBUNTU_INTENT_KINDS_WEIGHT`) and exported like the
shipped model (English-pruned `Q4_K_M` with imatrix). Both GGUF files were scored on CPU with the same prompts and
the runtime schema of `obuntu-os/obuntu` master, then judged by `tools/bench/promotion_gate.py`.

| Suite | Role | Shipped | Retrained | Paired wins / losses | McNemar p |
|---|---|---:|---:|---:|---:|
| intent-kinds, kind accuracy (n=1,200) | target | 77.00% | **96.25%** | 251 / 20 | < 0.0001 |
| `public-elements` (n=84) | guard | **100.00%** | 98.81% | 0 / 1 | 1.0 |
| `gym-steps` (n=201) | guard | 71.14% | **74.13%** | 14 / 8 | 0.29 |

Gate verdict: **keep the shipped model**. `public-elements` dropped by 1.19 points (one item of 84) and the guard
limit is 1.0. The drop is not statistically significant, but the limit applies either way.

Other numbers from the same runs:

| Metric | Shipped | Retrained |
|---|---:|---:|
| `open_app` misuse | 5.2% (62) | 1.0% (12) |
| `set` kind / capability / value | 97.5% / 63.6% / 46.4% | 95.8% / 91.7% / 85.3% |
| `open_app` kind / target | 62.1% / 44.2% | 92.5% / 90.8% |
| `in_app` kind / app | 43.1% / 20.5% | 99.0% / 95.8% |
| `open_url` kind / url | 94.2% / 78.3% | 99.2% / 95.8% |
| `gym-steps` action-type accuracy | 94.53% | 92.04% |

A later candidate has to hold `public-elements` within the limit. It should also be watched on the two places this
one lost ground: the kind of a settings request and the `gym-steps` action type.
