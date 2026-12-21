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

## Workflow

```bash
# once, anywhere with the data (CPU only)
shard_corpus.py train-tokenizer --out tok/tokenizer.json --source web=parquet:raw/fineweb --docs 15000
shard_corpus.py shard --out shards --tokenizer tok/tokenizer.json --workers 8 \
    --source web=parquet:raw/fineweb --source tools=jsonl:raw/toolace.jsonl --source code=jsonl:raw/code.jsonl
shard_corpus.py verify shards
```

Upload `shards/` as a Kaggle dataset, together with `token_loader.py`, `wsd.py`, `resume.py` and
`s2_sharded_pretrain.py` (or set `OBUNTU_S2_SCRATCH_DIR` to a checkout). Each session then runs the existing kernel with:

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

## Notes

- Shards never mix sources; the mix is set at load time (`OBUNTU_S2_WEIGHTS='{"web": 0.8, "code": 0.1, "tools": 0.1}'`,
  default = the corpus token mix), so small sources cycle through more epochs and no re-tokenising is needed.
- Documents may straddle shard boundaries; windows may span documents (separated by EOS), the usual packed-LM layout.
- Tokens per step = `OBUNTU_S2_BS * OBUNTU_S2_ACCUM * OBUNTU_S2_SEQ_LEN` (default 16 x GPUs x 8 x 512).
- A cap such as `--max_tokens web=3000000000` gives a smoke or staged corpus; re-run without or with a larger cap to extend it.
