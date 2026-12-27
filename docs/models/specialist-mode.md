# Specialist mode

Status: **router implemented** in `tools/router/specialist_mode.py`. Default is local Actor Lite.
No cloud route and no token cost. The 90% target uses OS-level help first, then Lite.
Pilot runtime wiring is the next OS change.

People should be able to talk to the computer and use it with the models already on the machine.
Larger local models are teachers. The student is always Lite.

## CPU floor, always on

| Specialist | Size | Job |
|---|---:|---|
| S1 | 17.5 MB | one-step OS command |
| Actor Pointer | 17.2 MB | pick a named accessibility element |
| Actor Lite | 333 MiB | talk, plan, chat, code, summaries, unsure clicks |
| OCR | 3.1 MB | read unlabelled text |
| Screen Det | 6.0 MB | boxes for unlabelled controls |
| Verifier | 5.3 KB | did the step change the screen |
| STT EN | 161 MiB | speech to text |

Resident disk is about 540 MB. This is the stack for every machine, including CPU-only and ARM.

## Talk and computer use

```
spoken? -> local STT
        -> OS help? setting, open app, files, window -> do it, verify, stop
        -> talk or plan on Actor Lite
        -> named element? pointer, else Actor Lite
        -> no usable tree? CPU detector + OCR + pointer
        -> verifier
```

Settings, opening an app, creating a folder and closing a window go to the OS.
The click loop is only for work the OS cannot do.

```bash
python3 tools/router/talk.py --spoken "turn the volume down"
python3 tools/router/obuntu_router.py --job talk
python3 tools/router/obuntu_router.py --job chat
```

Chat, coding and summaries stay on Actor Lite. They do not go to a cloud or subscription model.

## Optional local extras

Both stay off until opted in. Both stay on the machine.

| Extra | When | Env |
|---|---|---|
| Local vision | Actor 2B or Actor Pro for one canvas step | `OBUNTU_LOCAL_VISION=on` |
| Neon | shared local neural base plus a small adapter per job | `OBUNTU_NEON=on` and `OBUNTU_NEON_MODEL` |

S2, Actor and Actor Pro remain installed as teachers and as that optional vision fallback.
They are not the default.

## Distil to Lite

```bash
python3 tools/training/distill_to_lite.py \
    --actor-train ~/obuntu-models/intent-kinds/train/intent_kinds_actor.jsonl \
    --s2-train ~/obuntu-models/intent-kinds/train/intent_kinds_s2.jsonl \
    --eval ~/obuntu-models/intent-kinds/heldout \
    --out ~/obuntu-models/distill-lite
```

The mix has local parts only:

1. Actor Lite desktop actions from the train split
2. S2 plans rewritten as Lite plan rows
3. Talk rows: the same spoken request, the same local action
4. Gym train oracles mapped to OS actions (`label_gym_lite.py`)
5. Successful Gym train runs, including the click that actually worked

Held-out families stay out.

Held-out and `EVAL_ONLY` files are refused. After training, keep the new Lite only when
`tools/bench/promotion_gate.py` accepts it.

### First distillation run (2026-12-24): rejected by gate

Training `Qwen/Qwen3-0.6B` from scratch for 800 steps on the 21,011-row distillation mix without the
original 4,858-row click/gym-step base mix (`--base-mix`) produced large intent-routing gains but
catastrophically forgot element-clicking on CPU (`promotion_gate.py` kept the shipped model):

| Suite | Role | Shipped | Distilled | Gate |
|---|---|---:|---:|---|
| `intent-kinds` kind accuracy (n=1,200) | target | 76.42% | **92.33%** | +15.92 pts (p < 0.001) |
| `set-capability` (n=552) | guard | 63.22% | **79.17%** | held (+15.94 pts) |
| `open-app-target` (n=240) | guard | 44.58% | **94.17%** | held (+49.58 pts) |
| `public-elements` (n=84) | guard | **100.00%** | **0.00%** | failed (-100.00 pts) |
| `gym-steps` (n=201) | guard | **71.14%** | **27.86%** | failed (-43.28 pts) |

Future distillation runs must pass `--base-mix` (retaining the original click and gym-step rows) and
`--init-adapter` (resuming from the shipped LoRA adapter) or KL anchoring.

## CLI

```bash
python3 tools/router/obuntu_router.py --describe
python3 tools/router/tests/test_specialist_mode.py
python3 tools/training/tests/test_distill_to_lite.py
python3 tools/router/tests/test_obuntu_router.py
```
