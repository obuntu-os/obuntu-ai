# S2-scratch: tokenise once, train across chained sessions

Infrastructure for backlog #7/#8 in [efficiency-roadmap.md](efficiency-roadmap.md): the 135M planner saw ~57M tokens
(~0.4 tokens/param); the target is >= 2.7B (20 tokens/param). Streaming from the Hub every session is slow and rate
limited, so the corpus is tokenised once into uint16 shards and every 12-hour session resumes where the last stopped.

| File (`tools/training/scratch/`) | Role |
| --- | --- |
| `shard_corpus.py` | `train-tokenizer`, `shard`, `verify`. FineWeb-Edu parquet/stream plus code/JSON/tool-call jsonl -> fixed-size `<source>-NNNNN.u16` shards + `manifest.json` (shard sizes, tokenizer sha256, source mix, per-shard sha256). Deterministic, resumable, multiprocess. Refuses inputs under an `.EVAL_ONLY` marker. |
| `token_loader.py` | Memmap random-window reader. Rank-disjoint, no replacement within an epoch, weighted source mix, exact resume from a saved state, optional prefetch thread and pinned memory. |
| `wsd.py` | Warmup-Stable-Decay schedule in tokens (arXiv 2404.06395, 2405.18392). `extend()` lets a run grow from a stable-phase checkpoint. |
| `resume.py` | `SessionClock` (env `OBUNTU_SESSION_BUDGET_MIN`), atomic periodic `Checkpointer`, model/optimizer/scaler/schedule/loader state. |
| `s2_sharded_pretrain.py` | The training loop that ties them together (single GPU, DataParallel, or DDP under torchrun). |
| `grow.py` | Model growth: depth stacking (G_stack, arXiv 2405.15319) with an optional function-preserving init, Llama width growth, Adam-state carry, the re-warmed WSD continuation and equal-FLOPs planning. See [Growing the model mid-run](#growing-the-model-mid-run). |
| `growth_experiment.py` | The equal-FLOPs comparison of small / big-from-scratch / small-then-grown on a proxy model. |
| `engram.py` | Engram hashed n-gram memory: parameters that cost a table lookup instead of FLOPs. See [Engram n-gram memory](#engram-n-gram-memory) and [engram-ngram-memory.md](engram-ngram-memory.md). |
| `engram_experiment.py` | The equal-FLOPs comparison of dense / dense + Engram tables on the same proxy. |

## Workflow

```bash
# once, anywhere with the data (CPU only)
shard_corpus.py train-tokenizer --out tok/tokenizer.json --source web=parquet:raw/fineweb --docs 15000
shard_corpus.py shard --out shards --tokenizer tok/tokenizer.json --workers 8 \
    --source web=parquet:raw/fineweb --source tools=jsonl:raw/toolace.jsonl --source code=jsonl:raw/code.jsonl
shard_corpus.py verify shards
```

Upload `shards/` as a Kaggle dataset, together with `token_loader.py`, `wsd.py`, `resume.py`, `grow.py`, `engram.py`
and `s2_sharded_pretrain.py` (or set `OBUNTU_S2_SCRATCH_DIR` to a checkout). Each session then runs the existing kernel with:

```
OBUNTU_S2_SHARDS=/kaggle/input/<dataset>/manifest.json
OBUNTU_S2_TOTAL_TOKENS=2700000000      # planned total; the WSD decay occupies the last OBUNTU_S2_DECAY_FRAC (0.1)
OBUNTU_SESSION_BUDGET_MIN=720          # stops 10 min early (OBUNTU_SESSION_RESERVE_MIN), saving ckpt.pt first
OBUNTU_S2_RESUME_DIR=/kaggle/input/<previous-session-output>/obuntu-s2-scratch    # sessions 2..N
```

Without `OBUNTU_S2_SHARDS` the kernel behaves exactly as before. With it, the kernel pretrains only: it exits 0 as
"paused" at the budget, and writes `hf-pretrained/` and `pretrain_metrics.json` once `tokens_seen` reaches the plan.
The SFT stage is not wired to that checkpoint yet.

## Extending a run

Training longer than planned: resume with a larger `OBUNTU_S2_TOTAL_TOKENS` from a checkpoint that is still in the
stable phase (`tokens_seen` below the old `total * (1 - decay_frac)`). The learning rate keeps its plateau and the
decay moves to the new end. A checkpoint already in the decay phase, or a changed peak LR / warmup / decay shape, is refused.

## Growing the model mid-run

`grow.py` grows a trained model and `s2_sharded_pretrain.py` applies it on resume: when `OBUNTU_S2_LAYERS` is larger
than the depth of the checkpoint, the checkpoint is grown at that point and training continues from the same data
position as the deeper model.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OBUNTU_S2_LAYERS` | 16 | Depth to build. On resume: the checkpoint's depth unless set; larger grows, smaller is refused. |
| `OBUNTU_S2_PAUSE_AT_TOKENS` | unset | Checkpoint and exit 0 at this many tokens, to stop the small model exactly at the growth point. |
| `OBUNTU_S2_GROW_MODE` | `stack` | `stack` repeats the trained stack on top (G_stack, arXiv 2405.15319), `interleave` repeats every layer in place, `random` adds fresh blocks (control). |
| `OBUNTU_S2_GROW_NEW_SCALE` | 1.0 | Scale of the added blocks' `o_proj` / `down_proj`. 0 makes the grown model compute exactly the same function at the growth step. |
| `OBUNTU_S2_GROW_OPT` | `reset` | `copy` carries the Adam moments of every copied tensor; `reset` starts the optimizer fresh. |
| `OBUNTU_S2_GROW_REWARM_TOKENS` / `_FROM` | warmup / 0.1 | The lr restarts at 0.1 x the plateau and ramps back over this many tokens, then stable and decay as before. |

Growth needs a stable-phase checkpoint, like extending a run. `OBUNTU_S2_TOTAL_TOKENS` is the total of the whole run,
before and after growth. Training FLOPs (6 x params x tokens, summed over phases) are logged, saved in every checkpoint
and written to `pretrain_metrics.json`, so two runs can be compared at equal compute. The grown model is an ordinary
`LlamaForCausalLM` with more layers, so the GGUF export is unchanged.

### Does growth buy a bigger model for the same compute? Measured on a proxy: no

`growth_experiment.py` compares three arms at one training-FLOPs budget on a small Llama (d=256, 4 heads / 2 KV heads,
SwiGLU 704, tied 4,096-token BPE; sequence 256, 8,192 tokens per step, AdamW, peak lr 1e-3, WSD with a 10% sqrt
decay, bf16). Small = 6 layers, 5.48M params. Big = 10 layers, 8.43M params (1.54x). Data: the first 35,371 documents
of FineWeb-Edu `sample/10BT` (revision `87f09149`), 48M training tokens plus a 2M-token shard that no arm trains on.
Budget per arm: 1.446e15 FLOPs = 44.0M tokens through the small model (8.0 tokens/param) or 28.6M through the big one
(3.4 tokens/param). RTX 2000 Ada, 2026-12-21. Held-out loss in nats/token on 1.05M held-out tokens:

| Arm (all end at 1.446e15 FLOPs) | Params | Tokens | Seed 0 | Seed 1 | Mean | vs small | Train s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small, whole budget | 5.48M | 44.0M | 3.6005 | 3.5706 | 3.5855 | | 329 |
| Big from random init | 8.43M | 28.6M | 3.6119 | 3.6347 | 3.6233 | +0.0378 | 328 |
| Small for 15% of the budget, stack to big | 8.43M | 6.6M + 24.3M | 3.6130 | 3.5867 | 3.5998 | +0.0143 | 329 |
| Small for 30%, stack to big | 8.43M | 13.2M + 20.0M | 3.6149 | 3.5812 | 3.5981 | +0.0125 | 327 |
| Small for 50%, stack to big | 8.43M | 22.0M + 14.3M | 3.6167 | not run | | +0.0162 | 330 |
| Small for 30%, stack, new blocks zeroed (function-preserving) + Adam state copied | 8.43M | 13.2M + 20.0M | 3.6237 | not run | | +0.0232 | 329 |
| Small for 30%, interleave to big | 8.43M | 13.2M + 20.0M | 3.6302 | not run | | +0.0298 | 330 |

"vs small" is the difference to the small arm of the same seed, averaged over the seeds run.

- **No arm gave a 54%-bigger model at the same compute without a worse loss.** Plain stacking came closest: 0.011 to
  0.016 nats behind the small model in all four runs (about 1.1 to 1.6% in perplexity).
- **Stacking at 15% or 30% was no worse than training the big model from random init**: level on seed 0 (+0.001,
  +0.003), better on seed 1 (-0.048, -0.054). The same arm moves 0.02 to 0.03 between seeds, so two seeds do not
  establish a gain.
- Stacking raised the held-out loss by 0.08 to 0.11 at the growth step; it was back under its pre-growth loss by the
  next evaluation (2 to 8% of the budget later). The function-preserving variant had no jump and did not end better;
  it changed the init and the optimizer handling together and ran on one seed, so the two effects are not separated.
  Interleaving jumped more (+0.17) and ended worst.
- Equal FLOPs was equal GPU time here (327 to 330 s of training per arm; 133k tokens/s small, 87k tokens/s big).
- The budget is small. The small-vs-big gap narrowed steadily as it was spent (seed 0: 0.048, 0.029, 0.011 at 50%,
  75%, 100%; seed 1: 0.154, 0.095, 0.064), so a longer budget may reverse the order. That was not run.
- Also not covered: lr was not tuned per depth; the score is held-out loss, not planner quality; the proxy is 20x
  smaller than S2-scratch.

### If you still want to test it on S2-scratch

The 16-layer planner has 113.3M parameters; 26 layers is 176.2M (1.56x). `grow.py plan` gives the split that keeps
the compute of the plain 2.7B-token run:

```bash
grow.py plan --small-params 113271552 --big-params 176201472 --small-tokens 2.7e9 --grow-frac 0.3 --tokens-per-step 131072
# grow_at_tokens 809893888, grown_tokens 1215037440, total_tokens 2024931328
```

```
# phase 1, every session until it pauses: the normal 16-layer run, stopped at the growth point
OBUNTU_S2_LAYERS=16  OBUNTU_S2_TOTAL_TOKENS=2700000000  OBUNTU_S2_WARMUP_TOKENS=27000000
OBUNTU_S2_HOLDOUT_SHARDS=1  OBUNTU_S2_PAUSE_AT_TOKENS=809893888

# arm "grow", in its own output directory: resume phase 1's output as the 26-layer model
OBUNTU_S2_RESUME_DIR=<phase-1 output>  OBUNTU_S2_LAYERS=26  OBUNTU_S2_TOTAL_TOKENS=2024931328
OBUNTU_S2_WARMUP_TOKENS=27000000  OBUNTU_S2_HOLDOUT_SHARDS=1  OBUNTU_S2_GROW_MODE=stack

# arm "small", in its own output directory: OBUNTU_S2_RESUME_DIR=<phase-1 output> plus the phase-1 settings
# (it does not pause again)
```

Pin `OBUNTU_S2_WARMUP_TOKENS`: its default is 1% of the total, and a changed warmup is refused on resume. Both arms end
at the same `train_flops`; compare `val_loss` in their `pretrain_metrics.json`. Phase 1 is shared, so the test costs
0.7 of one budget on top of the plain run. Kaggle T4s train in fp16; growth itself is independent of the precision.

## Engram n-gram memory

`OBUNTU_S2_ENGRAM_TABLE_MULT` makes `s2_sharded_pretrain.py` train the planner with Engram tables (`engram.py`):
hashed 2- and 3-gram embedding rows added to the residual stream through a gate. The measurement, the sources and
the on-device path are in [engram-ngram-memory.md](engram-ngram-memory.md).

| Variable | Default | Meaning |
| --- | --- | --- |
| `OBUNTU_S2_ENGRAM_TABLE_MULT` | 0 (off) | Table parameters as a multiple of the plain model's parameters. |
| `OBUNTU_S2_ENGRAM_LAYERS` | `1,<depth // 2>` | Blocks whose input gets the memory. |
| `OBUNTU_S2_ENGRAM_LR_MULT` | 5 | Table learning rate / schedule learning rate (lazy Adam, no weight decay). |
| `OBUNTU_S2_ENGRAM_HOST_TABLE` | 0 | 1 keeps the table and its Adam moments in host RAM; only the rows of a step go to the GPU. |

- The FFN is narrowed (2048 to 1983 at the S2-scratch shape) so that backbone + Engram projections have no more
  parameters than the plain model. `params` and `train_flops` count those; the table is in `pretrain_metrics.json`
  under `engram`.
- One process on one GPU (`CUDA_VISIBLE_DEVICES`), not together with model growth. Resumed sessions take the Engram
  settings from the checkpoint; the checkpoint also carries the table and its optimizer state.
- A finished run writes `hf-backbone/` and `engram.pt` instead of `hf-pretrained/`: the backbone alone is not the
  trained model. The SFT stage and the GGUF export do not read the memory yet.

## Notes

- Shards never mix sources; the mix is set at load time (`OBUNTU_S2_WEIGHTS='{"web": 0.8, "code": 0.1, "tools": 0.1}'`,
  default = the corpus token mix), so small sources cycle through more epochs and no re-tokenising is needed.
- Documents may straddle shard boundaries; windows may span documents (separated by EOS), the usual packed-LM layout.
- Tokens per step = `OBUNTU_S2_BS * OBUNTU_S2_ACCUM * OBUNTU_S2_SEQ_LEN` (default 16 x GPUs x 8 x 512).
- A cap such as `--max_tokens web=3000000000` gives a smoke or staged corpus; re-run without or with a larger cap to extend it.
