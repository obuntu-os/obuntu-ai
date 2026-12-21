# Full fine-tuning beyond VRAM: block-coordinate optimisation with streamed layer weights

`tools/training/offload_ft.py` fine-tunes the weights of a decoder-only LM (Llama, Qwen2, Qwen3 families) on a GPU that cannot hold the model. It implements roadmap task D8 (block-wise full fine-tune) on top of D14 (layer streaming, `stream_offload.py`).

- Engine and a small CLI: `tools/training/offload_ft.py`
- Benchmark: `tools/training/bench/bench_offload_ft.py`
- Tests: `tools/training/tests/test_offload_ft.py` (and the streamer additions in `test_stream_offload.py`)

## Measured on the laptop

RTX 2000 Ada 8 GB (30 W cap), torch 2.14 cu130, bf16. The GPU was shared: `llama-server` held 3.3 GB throughout, so every run had **4.5 GB free** (4,486–4,507 MiB by `nvidia-smi` before each run; 4,111 for the 1.7B QLoRA baseline) and took `~/obuntu-models/gpu.lock`. Data: the synthetic planner data of `tools/datasets/gen_plans.py` (train split; the held-out loss is on 8 rows of its dev split, template families not in train). Micro-batch: 2 rows, about 1,550 tokens (1 row, about 770 tokens for 8B). `block_steps=10`, random block order. Embeddings and LM head frozen (`train_embeddings` off), so the trained part is the decoder: 0.44B of Qwen3-0.6B, 3.63B of Qwen3-4B, 6.95B of Qwen3-8B.

### Largest model that full-fine-tunes in the free VRAM

| Model | Parameters | Method | Trainable at once | Peak GPU GiB (allocated / reserved) | Host RAM GiB | tok/s |
|---|---|---|---|---|---|---|
| SmolLM2-360M | 0.36B | plain full FT (fp32 master, 8-bit AdamW) | 362M | 3.58 / 3.86 | 1.3 | 3069 |
| Qwen2.5-0.5B | 0.49B | plain full FT (fp32 master, 8-bit AdamW) | - | **does not fit** (CUDA out of memory, at 3.79 GiB) | - | - |
| Qwen3-0.6B | 0.60B | plain full FT (fp32 master, 8-bit AdamW) | - | **does not fit** (CUDA out of memory, at 4.10 GiB) | - | - |
| Qwen3-0.6B | 0.60B | `offload_ft` layer blocks, streamed | 16M | 1.17 / 1.29 | 2.8 | 3651 |
| Qwen3-1.7B | 1.72B | `offload_ft` layer blocks, streamed | 50M | 2.09 / 2.29 | 5.8 | 1607 |
| Qwen3-4B | 4.02B | `offload_ft` stripe blocks, 1/36 of the rows, streamed | 102M | 3.15 / 3.46 | 13.1 | 409 |
| Qwen3-4B | 4.02B | `offload_ft` layer blocks, streamed | 101M | 3.10 / 3.40 | 10.6 | 701 |
| Qwen3-8B | 8.19B | `offload_ft` stripe blocks, 1/36 of the rows, 8-bit AdamW, streamed | 194M | 3.69 / 4.11 | 21.8 | 221 |
| Qwen3-8B | 8.19B | `offload_ft` layer blocks, 8-bit AdamW, streamed | 193M | 3.69 / 3.80 | 20.1 | 336 |

- Plain full fine-tuning (every weight an fp32 master on the GPU, 8-bit AdamW, bf16 autocast, gradient checkpointing, answer-only chunked CE) stops at **SmolLM2-360M**: Qwen2.5-0.5B and Qwen3-0.6B run out of memory.
- `offload_ft` trains **Qwen3-8B** in about the same GPU memory (3.69 GiB allocated against 3.58; 3.80–4.11 reserved against 3.86), and Qwen3-4B in less (3.15 allocated, 3.46 reserved). By parameter count that is **22× the plain ceiling** (8.19B against 0.36B; 19× counting only the weights being trained).
- Against the roadmap's estimate for an empty GPU (plain full fine-tuning up to about 0.6B in ~6.5 GB, not measurable while the inference server is resident) it is about 14×, and the engine would have more room as well.
- The Host RAM column is the process's anonymous + shared resident memory at the end of the run: the pinned bf16 copy (15.3 GiB for 8B) plus the fp32 residuals of what has been trained so far. After a full sweep that is about twice the pinned copy; `master_bits=16` avoids the residuals.

Worst case for memory and speed is the bottom layer being the active block (full-depth backward, most checkpoints). Measured with layer 0 active on fixed 1,024-token rows:

| Model | Method | Trainable at once | Peak GPU GiB (allocated / reserved) | tok/s |
|---|---|---|---|---|
| Qwen3-4B | `offload_ft` layer blocks, streamed | 101M | 3.15 / 3.38 | 473 |
| Qwen3-8B | `offload_ft` layer blocks, 8-bit AdamW, streamed | 193M | 3.71 / 3.82 | 287 |
| Qwen3-8B | `offload_ft` matrix blocks, streamed | 50M | 2.98 / 3.05 | 300 |

`granularity=matrix` brings Qwen3-8B down to 2.98 GiB with full-precision AdamW state.

### Loss after the same number of steps

Held-out loss after 150 optimizer steps (100 for 4B and 8B). Learning rates: the best of a small sweep on SmolLM2-360M for each method (plain 1e-4, LoRA 2e-4, blocks 3e-4), and 1e-4 for layer blocks on the Qwen3 models, where it did better.

| Model | Method | Trainable at once | lr | Peak GPU GiB (allocated / reserved) | tok/s | Held-out loss, before → after |
|---|---|---|---|---|---|---|
| SmolLM2-360M | plain full FT (fp32 master, 8-bit AdamW) | 362M | 1e-4 | 3.58 / 3.86 | 3069 | 1.105 → 0.025 |
| SmolLM2-360M | plain full FT (fp32 master, 8-bit AdamW) | 362M | 2e-5 | 3.58 / 3.86 | 3062 | 1.105 → 0.044 |
| SmolLM2-360M | LoRA r32 (bf16 base on the GPU) | 17M | 2e-4 | 1.15 / 1.28 | 3858 | 1.106 → 0.047 |
| SmolLM2-360M | `offload_ft` stripe blocks, 1/8 of the rows, streamed | 39M | 3e-4 | 0.89 / 1.03 | 3406 | 1.106 → 0.036 |
| SmolLM2-360M | `offload_ft` stripe blocks, 1/32 of the rows, streamed | 10M | 3e-4 | 0.56 / 0.65 | 3628 | 1.106 → 0.074 |
| SmolLM2-360M | `offload_ft` layer blocks, streamed | 10M | 3e-4 | 0.54 / 0.61 | 6617 | 1.106 → 0.099 |
| Qwen3-0.6B | plain full FT (fp32 master, 8-bit AdamW) | - | - | **does not fit** (CUDA out of memory, at 4.10 GiB) | - | - |
| Qwen3-0.6B | LoRA r32 (bf16 base on the GPU) | 20M | 2e-4 | 1.90 / 2.15 | 2564 | 1.081 → 0.020 |
| Qwen3-0.6B | `offload_ft` stripe blocks, 1/28 of the rows, streamed | 16M | 1e-4 | 1.18 / 1.36 | 1999 | 1.083 → 0.038 |
| Qwen3-0.6B | `offload_ft` stripe blocks, 1/28 of the rows, streamed | 16M | 3e-4 | 1.18 / 1.36 | 1995 | 1.083 → 0.052 |
| Qwen3-0.6B | `offload_ft` layer blocks, streamed | 16M | 1e-4 | 1.17 / 1.29 | 3651 | 1.080 → 0.043 |
| Qwen3-0.6B | `offload_ft` layer blocks, all layers resident | 16M | 1e-4 | 1.90 / 2.02 | 4035 | 1.080 → 0.048 |
| Qwen3-1.7B | LoRA r32 (bf16 base on the GPU) | - | - | **does not fit** (cuBLAS failed with the GPU nearly full, at 4.07 GiB) | - | - |
| Qwen3-1.7B | QLoRA r32 (NF4 base on the GPU) | 35M | 2e-4 | 2.33 / 2.65 | 1243 | 1.900 → 0.019 |
| Qwen3-1.7B | `offload_ft` stripe blocks, 1/16 of the rows, streamed | 88M | 3e-4 | 2.54 / 2.85 | 897 | 1.953 → 0.099 |
| Qwen3-1.7B | `offload_ft` stripe blocks, 1/16 of the rows, streamed | 88M | 3e-4 | 2.54 / 2.85 | 903 | 1.953 → 0.037 |
| Qwen3-1.7B | `offload_ft` stripe blocks, 1/16 of the rows, streamed | 88M | 1e-4 | 2.54 / 2.85 | 924 | 1.953 → 0.044 |
| Qwen3-1.7B | `offload_ft` layer blocks, streamed | 50M | 1e-4 | 2.09 / 2.29 | 1607 | 1.955 → 0.030 |
| Qwen3-4B | QLoRA r32 (NF4 base on the GPU) | 66M | 2e-4 | 4.02 / 4.20 | 507 | 1.393 → 0.022 |
| Qwen3-4B | `offload_ft` stripe blocks, 1/36 of the rows, streamed | 102M | 3e-4 | 3.15 / 3.46 | 409 | 1.464 → 0.028 |
| Qwen3-4B | `offload_ft` layer blocks, streamed | 101M | 1e-4 | 3.10 / 3.40 | 701 | 1.459 → 0.032 |
| Qwen3-8B | QLoRA r32 (NF4 base on the GPU) | - | - | **does not fit** (CUDA out of memory) | - | - |
| Qwen3-8B | `offload_ft` stripe blocks, 1/36 of the rows, 8-bit AdamW, streamed | 194M | 3e-4 | 3.69 / 4.11 | 221 | 1.374 → 0.022 |
| Qwen3-8B | `offload_ft` layer blocks, 8-bit AdamW, streamed | 193M | 1e-4 | 3.69 / 3.80 | 336 | 1.369 → 0.041 |

What this does and does not show:

- **Where plain full fine-tuning fits, it is the best per step** (0.025 against 0.036 for the best block setting at 360M). Training one block at a time is not free.
- **Against LoRA r32 at the same size, LoRA is as good or better per step.** At 360M stripe blocks with 1/8 of the rows are level with it. At 0.6B and 1.7B (Q)LoRA is clearly better (0.018–0.020 against 0.038–0.052, and 0.019 against 0.030–0.099). At 4B QLoRA is ahead by less than the noise (0.022 against 0.028–0.032), and the engine needs less GPU memory (3.15 against 4.02 GiB). At 8B neither plain nor resident QLoRA fits (streamed QLoRA does: 2.79 GB, PR #63).
- **A bigger model trained this way reaches the loss of the plain ceiling model.** Qwen3-8B gets to 0.022 in 100 steps and Qwen3-4B to 0.028; SmolLM2-360M with plain full fine-tuning gets to 0.025–0.044 in 150.
- **The numbers are noisy.** The held-out set is 8 rows and each configuration ran once or twice. The same configuration gave 0.099 and 0.037 (1.7B stripes, both in the table), 0.044 with an earlier revision of the engine and 0.028 with this one (4B stripes), and 0.020 and 0.018 (0.6B LoRA). Differences below about 0.02 mean nothing, and the 1.7B stripe rows show that a single run at lr 3e-4 can be off by much more.
- **The learning rate matters more than the block shape**, and its best value depends on the model: at 360M layer blocks went from 0.253 (1e-4) to 0.099 (3e-4); at 0.6B stripes did better at 1e-4 (0.038) than at 3e-4 (0.052).
- On a pure memorisation task (the synthetic token task of the benchmark's default mode) one random layer at a time learnt almost nothing in 110 steps (8.0 → 7.2 at 360M, lr 1e-4, earlier revision of the engine) while plain reached 1.26 and LoRA 1.02. Not re-measured with stripes or a tuned learning rate.

### Throughput

- Streaming costs little when the model is small: Qwen3-0.6B layer blocks run at 3,651 tok/s streamed and 4,035 with every layer resident (−10%), for 0.73 GiB less GPU memory. Losses agree within noise (0.043 and 0.048), and at 360M to three decimals after 50 steps (0.278 and 0.279).
- Layer blocks are about 1.5–1.8× faster per step than stripe blocks, because the backward stops at the active layer: at 4B a block near the top (layer 33 of 36) ran at 1,167 tok/s and one near the bottom (layer 5) at 502.
- **At 8B the weight traffic is as large as the compute.** A stripe step moves about 24 GiB of weights (two passes over 36 layers) in 3.5 s, about 7 GiB/s sustained, which is around the pinned host-to-device rate of this GPU at its 30 W cap (PR #63 measured 6.4 GB/s). More tokens per micro-batch would amortise it but need more activation memory.
- Per token, Qwen3-8B (221–336 tok/s) is 9–14× slower than plain full fine-tuning of the 360M model (3,069 tok/s), for a model 22× the size.

## How it works

Three pieces.

**1. Block-coordinate optimisation** (BAdam, arXiv 2404.02827; LISA, arXiv 2403.17919).

- The parameters are split into blocks, and exactly one block is trainable at a time. Only that block has an fp32 master copy, a gradient and AdamW state on the GPU.
- After `block_steps` optimizer steps the block is stored back and the next one takes over, with a fresh AdamW (as in BAdam). The order is `ascending`, `descending` or `random` (a new permutation per sweep).
- Every block is trained once per sweep, so this is full fine-tuning: the result is an ordinary checkpoint with no adapter.
- Gradient accumulation and clipping work as usual, because the active block has a normal gradient.

Block shapes (`granularity`):

| Value | A block is | Notes |
|---|---|---|
| `layer` (default) | one decoder layer | the backward stops at that layer (see below), so it is the fastest per step |
| `sublayer`, `matrix` | half a layer (attention / MLP), or one weight matrix | smaller blocks, for when a whole layer does not fit |
| `stripe` | the same slice of rows of every weight matrix in every layer, plus all norm scales and biases | every layer learns at every step; `stripes=D` sets the slice to 1/D of the rows (default: the layer count, so a stripe is as big as a layer) |

`train_embeddings` adds row ranges of the embedding / LM head matrix as further blocks, each no bigger than the biggest decoder block.

**2. Layer-weight streaming** (`stream_offload.LayerStreamer`).

- Every frozen decoder layer lives as bf16 in pinned host RAM, one exact-size buffer per layer. A layer is copied into one of `stream_buffers` GPU slots (default 2) one layer ahead of the computation, on a side CUDA stream, with CUDA events ordering the copy against the compute stream.
- The engine drives the streamer itself, because its backward pass is its own loop and not autograd's. The streamer gained a small API for that: `finalize(hooks=False)`, `ensure(i, direction, limit)`, `prefetch_layer`, `detach` / `attach` (a layer leaves streaming while it is the trainable block), writable `host_views` with `invalidate`, and `bind` / `release_to_host` (to save a checkpoint).
- Two things are not in the streamer and stay in the engine. The LM head: it is not a decoder layer and may be tied to the embedding, which the streamer keeps resident; with `head=streamed` the engine copies it to the GPU only for the loss. And the input embedding lookup, which the engine does in host RAM for tied and untied models alike.
- `resident_layers=N` keeps the top N layers on the GPU permanently when there is memory to spare; `N >= n_layers` turns streaming off.

**3. fp32 masters that survive a block switch.**

Rounding a master to bf16 when its block is put away drops every update smaller than half a bf16 step, which is 2^-9 of the weight. A norm scale near 1.0 has to move by 0.004 to change at all.

- `master_bits=32` (default): the host keeps the low 16 bits of each trained master next to the bf16 weights. The GPU still streams bf16 only, and re-activating a block restores its fp32 master bit for bit. This is the precision of ordinary mixed-precision training (fp32 master, bf16 compute). It costs up to 2 more bytes of ordinary (not pinned) host RAM per trained parameter.
- `master_bits=16`: bf16 only. `writeback=stochastic` then rounds without bias; `nearest` loses small updates.

### One micro-batch

1. **Forward**, under `no_grad`, through the model's own forward. Hooks on the decoder layers call the streamer and keep each layer's input as an activation checkpoint, but only from the lowest trainable layer upwards.
2. **Loss** on the answer positions only. The LM head is applied to `ce_chunk` positions at a time and each chunk is back-propagated immediately, so the (positions × vocabulary) logits never exist at once.
3. **Backward** by hand, top layer first: bring the layer's weights back (reverse order, prefetched), recompute it with a graph from its checkpoint, take one vector-Jacobian product.
4. **Early stop.** The backward ends at the lowest trainable layer. Nothing below it is recomputed, fetched or back-propagated, and that layer does not compute the gradient with respect to its input. With layer blocks this is about half of the recompute and backward of ordinary checkpointed training, averaged over a sweep. A stripe block touches every layer, so its backward always runs to the bottom.

## Memory

On the GPU, with P = parameters of the biggest block, L = bf16 bytes of one decoder layer, H = bf16 bytes of the head matrix:

| Item | Bytes |
|---|---|
| Active block: fp32 master + fp32 gradient + AdamW state | P × (4 + 4 + 8), or P × (4 + 4 + 2) with `optimizer=adamw8bit` |
| bf16 casts of the active matrices while their layer runs | up to P × 2 |
| Rest of the active layer (frozen part, bf16) | L − 2 P for `sublayer` / `matrix` |
| Stream slots | `stream_buffers` × L |
| LM head | H, always (`resident`) or only during the loss (`streamed`) |
| Activation checkpoints | tokens × hidden × 2 per layer above the lowest trainable one |
| One chunk of logits | `ce_chunk` × vocabulary × about 12 |

Host RAM: 2 bytes per parameter pinned, plus up to 2 bytes per trained parameter with `master_bits=32`. The loaded checkpoint itself is file-mapped while it is copied into the pinned buffers, so peak RSS is higher than what the run holds.

To make a model fit: a finer `granularity` or more `stripes` (smaller P), `optimizer=adamw8bit`, `head=streamed`, a smaller `ce_chunk`, and fewer tokens per micro-batch (accumulate instead).

## Use

```python
from offload_ft import OffloadConfig, OffloadFT

eng = OffloadFT.from_pretrained("Qwen/Qwen3-4B", OffloadConfig(granularity="stripe", head="streamed", lr=3e-4))
for x, y, att in batches:                      # CPU LongTensors; y is -100 where no loss is taken
    loss, n = eng.forward_backward(x, y, att)  # one micro-batch; call several times to accumulate
    eng.step()                                 # AdamW on the active block; switches block every block_steps
eng.save_pretrained(out_dir)                   # plain HF checkpoint (+ the fp32 residuals for an exact resume)
torch.save(eng.state_dict(), out_dir / "trainer_state.pt")   # schedule, active master, optimizer state
```

A small CLI trains on a chat-format jsonl (`{"messages": [...]}`, the last message is learnt) and resumes from `OUT/checkpoint`:

```bash
flock ~/obuntu-models/gpu.lock python tools/training/offload_ft.py --base Qwen/Qwen3-4B \
    --train-file chat.jsonl --out DIR --granularity stripe --head streamed --lr 3e-4 [--resume]
```

It refuses a training file under a directory marked `.EVAL_ONLY`. On this machine run large models under a memory cap (`systemd-run --user -p MemoryMax=... -p MemorySwapMax=0`).

## Caveats and limits

- **Convergence per step is below plain full fine-tuning**, and below LoRA at some sizes (see above). Each step moves a few percent of the weights and AdamW restarts at every block switch. Use it for models that do not fit otherwise.
- **Short runs only.** 100–150 steps visit 10–15 of 28–36 blocks: not one full sweep. Behaviour over several sweeps is not measured.
- **Loss, not task quality.** The held-out loss is on a few rows of synthetic planner data. No benchmark was run.
- **Embeddings and head were frozen in the benchmark.** `train_embeddings` trains them as row-range blocks and is covered by the tests, but was not benchmarked at 4B / 8B.
- **Stripe blocks need every weight matrix of a layer to be an `nn.Linear`.** Their 1-D tensors (norm scales, biases) train with every stripe.
- **Host RAM.** 2 bytes per parameter pinned, plus up to 2 more with `master_bits=32`: about 31 GB for an 8B model after a full sweep. Saving a checkpoint writes the bf16 model and the residual file.
- **Layers run without dropout**, because a layer is recomputed in the backward pass. One CUDA device.
- **The learning rate needs tuning per model.** The default (1e-4) is a starting point.
- **Shared GPU.** All numbers were taken with 4.5 GB free and other jobs taking turns on the GPU; with the inference server stopped there is room for bigger blocks or more tokens per step, which was not measured.
- A natural next step if convergence per step matters more than "no adapter at any time": train a low-rank update of every matrix and merge it into the streamed weights every K steps (ReLoRA-style, arXiv 2307.05695, cited from memory). Not implemented.
