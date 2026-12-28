# Engram n-gram memory for the scratch Llama: an equal-compute test

Compute, not memory, limits how big a from-scratch model we can train ([efficiency-roadmap.md](efficiency-roadmap.md)
§3.1). Engram adds parameters that are looked up instead of multiplied: the last two and three tokens are hashed into
rows of an embedding table and the rows are added to the residual stream through a gate. This page records what
was built, what was checked against the sources, the equal-FLOPs measurement on the growth-study proxy, and what
running it on a device would take.

| File (`tools/training/scratch/`) | Role |
| --- | --- |
| `engram.py` | Token compression map, hash constants, the n-gram hash (numpy and torch), `EngramLayer` (fused key/value projection + gate), `EngramLlama` (an HF `LlamaForCausalLM` with the memory injected at chosen blocks), `TableAdam` / `HostTable` (lazy Adam on the looked-up rows, table on the GPU or in host RAM), `account` (FLOP-bearing vs table parameters) and `llama_cpp_export` (tensor and metadata layout). |
| `engram_experiment.py` | The equal-FLOPs comparison: dense baseline, deeper dense model, baseline + Engram. |
| `s2_sharded_pretrain.py` | Trains the S2-scratch planner with the tables when `OBUNTU_S2_ENGRAM_TABLE_MULT` is set ([recipe](#s2-scratch-recipe-kaggle-the-sharded-pipeline)). |
| `tests/test_engram.py` | 31 tests; the 15 that need only numpy run in CI. |

## Sources, and what was checked against them

| Source | What was read | What was checked |
| --- | --- | --- |
| Cheng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*, [arXiv 2601.07372](https://arxiv.org/abs/2601.07372) | The arXiv HTML (first 100k characters: sections 2, 4.1, 6.2, 6.4, Table 1), through a fetch tool that returned the quoted sentences | Design choices below are tied to those sentences. Nothing in the appendix was read. |
| [`deepseek-ai/Engram`](https://github.com/deepseek-ai/Engram), `engram_demo_v1.py` (Apache-2.0) | The whole file (422 lines) | The demo's own `CompressedTokenizer` and `NgramHashMapping` classes were run locally next to `engram.py` on the proxy's 4,096-token tokenizer: identical token map (4,096 -> 3,412 ids), identical primes, multipliers and hash rows for three configurations. One-off check, not in CI (it needs `tokenizers` and `sympy`). |
| llama.cpp checkout b13018: `src/models/deepseek41.cpp` (`engram_hash`, `build_engram`, the tensors), `conversion/deepseek41.py`, `src/llama-kv-cache.cpp` (`get_prev_tokens`), `src/models/qwen4exp.cpp`, `src/models/gemma3n.cpp` | The Engram code paths | `tests/test_engram.py` ports `engram_hash` (uint64) and `build_engram` to Python and checks them against `engram.py` on the tensors `llama_cpp_export` writes. The patched `llama` architecture is checked against PyTorch end to end by `tools/llamacpp/engram/parity.py` (below). |

What the paper says (quotes from the HTML):

- Token compression: token ids that are the same text after normalisation ("NFKC, lowercasing, etc.") share one id;
  "this process achieves a 23% reduction in the effective vocabulary size for a 128k tokenizer" (§2.2). On our
  4,096-token BPE the demo's normaliser merges 16.7%.
- Hash: n-grams of order 2..N, K heads per order, each head its own prime-sized table, the index "implemented as a
  lightweight multiplicative-XOR hash" (§2.2). Engram-27B: "the maximum N-gram size to 3, the number of heads to 8,
  and the dimension to 1280" (§4.1).
- Gate: a sigmoid of the scaled dot product of the RMSNorm-ed hidden state and key (Eq. 4); when the memory
  conflicts with the context the gate "tends toward zero, effectively suppressing the noise" (§2.3).
- Convolution: "a kernel size w (set to 4), dilation (set to the max N-gram order) and SiLU activation", "initialized to
  zero to strictly preserve the identity mapping" (§2.3, §4.1). Removing it "only marginally degrades performance" (§6.2).
- Placement: "we instantiate the module at layers 2 and 15" (27B, §4.1); the 3B ablation "inserts Engram at Layers 2
  and 6"; "Layer 2 achieves the best single-layer performance" and deeper is worse (§6.2).
- Table training: "the embedding parameters are updated using Adam" with "a learning rate scaled by 5x" and "no weight
  decay" (§4.1).
- Their result: 3B MoE baseline validation loss 1.808, with a 1.6B-parameter Engram 1.768 (§6.2), after 262B tokens.
  Engram-27B has 26.7B parameters, 5.7B of them Engram (Table 1). The components whose removal hurts most are
  branch-specific fusion, the gate and token compression (§6.2).
- Offload: a 100B-parameter table in host memory costs at most 2.8% throughput (§6.4, their hardware).

Where the code and the paper differ, `engram.py` follows the code that runs:

- The gate is `sigmoid(sign(x) * sqrt(|x|))` of the scaled dot product in the demo and in llama.cpp, plain `sigmoid(x)`
  in the paper's Eq. 4.
- The demo's projections have a bias and a convolution follows the gate; llama.cpp's `deepseek41` graph has neither
  (one fused bias-free `engram_kv` matrix, `engram_gate` = the two RMSNorm gains multiplied). The default here is the
  `deepseek41` form, so that the tensors map one to one. `conv_kernel=4` adds the paper's convolution.
- The paper's backbone has four residual branches with a key projection each. A Llama has one, so this is the
  single-branch case (`hc_mult = 1` in llama.cpp's terms). Branch-specific fusion, one of the three components the
  paper found most important, has no counterpart here.
- The table optimiser's betas are not given in the paper. `TableAdam` uses the backbone's (0.9, 0.95): the update is
  lazy with a global step count, and with beta2 = 0.999 the first update of a row first seen late would be about 3x
  the learning rate.

## What `engram.py` computes

Per position, for each Engram layer (a block index whose input gets the memory; default the 2nd block and the
middle block):

```
c          = token_map[token]                                   compressed id
mix_n      = c_t*m_0 XOR c_{t-1}*m_1 XOR ... XOR c_{t-n+1}*m_{n-1}      n = 2, 3; positions before the start use the pad token
row_{n,k}  = mix_n mod prime_{n,k} + offset_{n,k}               8 heads per order, 16 rows per layer and position
e          = concat(table[row_{n,k}])                           16 rows x 16 values = 256 = d on the proxy
key, value = W_kv e                                             one bias-free matrix [2d, 256]
gate       = sigmoid(ssqrt(<RMSNorm_q(h), RMSNorm_k(key)> / sqrt(d)))
h          = h + gate * value
```

- The multipliers are odd and below int64 max / compressed vocabulary, so the int64 arithmetic of the trainer and the
  uint64 arithmetic of llama.cpp agree. All heads of all layers sit back to back in one `[rows, 16]` table.
- Training: the table is a sparse-gradient embedding stepped by lazy Adam (`torch.optim.SparseAdam`): only the rows a
  step looked up move, and only their moments. `host_table=True` keeps the table and its moments in host RAM, sends
  the unique rows of each step to the GPU and applies the same update on the CPU; the two give the same weights to
  1e-6 (tested). A host table can be stored as float16 or bfloat16; its moments stay float32.
- Accounting (`account`): `flop_params` = backbone + `W_kv` + gate gains is what training (6 x N x T) and inference
  (2 x N per token) pay for. The table is counted separately: 32 row reads per token for two layers, plus an estimated
  12 flops per looked-up value for the gradient add and the Adam update (6,144 per token on the proxy, 0.02% of the
  32.8M the dense part costs).

## The equal-FLOPs measurement

**Result: positive on this proxy.** With tables twice the size of the dense model, held-out loss ended 0.130
nats/token lower than the dense baseline at the same training FLOPs, the same tokens and the same inference FLOPs
per token (seeds: -0.137, -0.123; 12% lower perplexity). The two dense seeds differ by 0.030. The lookups are not
free in time: the Engram arms ran 12% fewer tokens/s, so the same FLOPs took 13% longer on this GPU. Given only the
tokens that fit the dense arm's GPU time (11% fewer FLOPs), the Engram arm still ended 0.115 lower (one seed).

Setup: the proxy of the growth study ([s2-scratch-shards.md](s2-scratch-shards.md#growing-the-model-mid-run)),
unchanged. Llama d=256, 6 layers, 4 heads / 2 KV heads, SwiGLU 704, tied 4,096-token BPE; sequence 256, 8,192
tokens per step, AdamW, peak lr 1e-3, WSD with a 10% sqrt decay, bf16. Data: the first 35,371 documents of
FineWeb-Edu `sample/10BT`, 48M training tokens plus a 2M-token shard no arm trains on. Budget per arm: 1.446e15
training FLOPs = 44.0M tokens through the 5.48M-parameter baseline. RTX 2000 Ada (8 GB, shared), 2026-12-22.
Held-out loss in nats/token on 1.05M held-out tokens, the same windows for every arm.

- **Dense** is `growth_experiment.py`'s small arm. It reproduced the growth study's values to the last digit on both
  seeds (3.6005, 3.5706), so a rerun with the same seed adds no noise on this machine.
- **Engram** adds the memory at blocks 1 and 3 (the 2nd block and the middle): 2- and 3-grams, 8 heads per order,
  16-value rows, table lr 5x the schedule's, no weight decay. To pay for the two 256 x 512 projections the FFN is
  narrowed from 704 to 646, which leaves 5,471,488 FLOP-bearing parameters against the baseline's 5,475,584. So
  the arms match in training FLOPs, in tokens (four more steps fit the Engram arm's budget) and in inference FLOPs
  per token; the Engram arm additionally reads 32 table rows per token.
- **Dense, 13 layers** has about the total parameter count of the 1x Engram arm (10.64M vs 11.03M), all of it dense,
  so the same FLOPs buy it 22.6M tokens.

| Arm (all end at 1.446e15 training FLOPs) | FLOP-bearing params | Table params | Tokens | Seed 0 | Seed 1 | Mean | vs dense | Tokens/s | Train s | Peak GPU MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense, 6 layers | 5.48M | 0 | 44.0M | 3.6005 | 3.5706 | 3.5855 | | 123.6k | 356 | 1,214 |
| + Engram, table 1x | 5.47M | 5.56M | 44.0M | 3.4813 | not run | | -0.119 | 110.0k | 400 | 1,379 |
| + Engram, table 2x | 5.47M | 11.02M | 44.0M | 3.4635 | 3.4475 | 3.4555 | -0.130 (-0.137, -0.123) | 109.3k | 403 | 1,441 |
| + Engram, table 4x | 5.47M | 21.99M | 44.0M | 3.4453 | not run | | -0.155 | 108.7k | 405 | 1,567 |
| + Engram, table 2x, no token compression | 5.47M | 11.02M | 44.0M | 3.4649 | not run | | -0.136 | 109.2k | 403 | 1,441 |
| Dense, 13 layers | 10.64M | 0 | 22.6M | 3.6963 | not run | | +0.096 | 63.3k | 358 | 2,041 |

"vs dense" is the difference to the dense arm of the same seed.

Held-out loss of the 2x arm minus the dense arm, by share of the FLOPs budget (the lr decay is the last 10%):

| Seed | 8% | 25% | 42% | 58% | 75% | 92% | 100% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -0.274 | -0.177 | -0.094 | -0.107 | -0.141 | -0.145 | -0.137 |
| 1 | -0.259 | -0.063 | -0.107 | -0.120 | -0.134 | -0.128 | -0.123 |

- **Size of the effect against noise.** The paired differences are -0.137 and -0.123. The dense arm moves 0.030
  between the two seeds and the Engram arm 0.016. Two seeds are not a significance test, but all seven Engram runs
  on the GPU ended at least 0.097 below the dense run they are paired with.
- **Not only a head start.** The gap is largest at the first evaluation, narrows to between -0.06 and -0.09 over
  the first third to half of the budget, and then holds between -0.11 and -0.15 from 58% to the end on both seeds.
- **Bigger tables help a little.** 1x, 2x, 4x end at -0.119, -0.137, -0.155 on seed 0. Each doubling adds about
  0.018, which is smaller than the seed-to-seed spread and was run on one seed, so the order is suggestive only.
- **The same parameters as dense layers lose.** The 13-layer dense model ended 0.096 behind the baseline and 0.215
  behind the 1x Engram arm of about the same total size. The gain comes from the lookup, not from parameter count.
- **Token compression made no difference here.** With every token keeping its own id the 2x arm ended at 3.4649
  against 3.4635. The paper lists compression among its three most important components; on a 4,096-token BPE it
  merges 17% of the ids and, on one seed, changes nothing measurable.
- **Cost outside FLOPs.** 109.3k against 123.6k tokens/s (-11.6%), 403 s against 356 s. The extra time per token
  was 1.0 to 1.2 microseconds on all three model shapes measured (hash, 32 row reads, sparse Adam). Peak GPU memory
  rose by 165, 227 and 353 MB for the 1x, 2x and 4x tables (table, two Adam moments, activations).
- **At equal GPU time it still wins.** A 2x arm given 39.0M tokens (44.0M x 357.7 s / 403.4 s, the tokens that fit
  the dense arm's training time at the throughputs above; 88.6% of the FLOPs, its own full schedule) ended at 3.4850
  on seed 0, 0.115 below the dense arm. That run came two hours later on a busier machine and ran at 94.2k tokens/s
  instead of 109.1k, so its own clock shows 414 s; the equal-time claim rests on the earlier back-to-back throughputs.

Other shapes, one seed each:

| Setting | Dense | + Engram 2x | Difference | Tokens/s, dense -> Engram |
| --- | --- | --- | --- | --- |
| d=128, 4 layers (1.26M params), 44M tokens = 35 tokens/param | 3.9705 | 3.8735 | -0.097 | 334.6k -> 239.4k |
| d=256, 6 layers, 16,384-token BPE (8.62M params), 30M tokens | 4.3278 | 4.2296 | -0.098 | 81.9k -> 75.3k |
| CPU pilot, d=128, 4 layers, 6M tokens = 4.8 tokens/param (fp32) | 4.7918 | 4.4847 | -0.307 | |

- **The gain shrinks as a model sees more tokens per parameter.** The same 1.26M-parameter model gains 0.307 at 4.8
  tokens/param and 0.097 at 35, and inside the 35 tokens/param run the gap narrows steadily through the second half
  (-0.181 at 50%, -0.139 at 75%, -0.097 at the end). The S2-scratch plan is 24 tokens/param, so expect less than the
  proxy's 0.13 there. How much less is not known.
- **It carries to the S2 tokenizer size.** With a 16,384-token BPE (the size S2-scratch uses; trained on the same
  corpus) the difference is -0.098 after 30M tokens, easing from -0.11 to -0.10 through the second half.
- **Table learning rate.** The only setting compared: on the CPU pilot 5x (the paper's value) ended at 4.4847 and
  1x at 4.5716. Everything else ran once with the values above.

Table in host RAM against table on the GPU (2x table, a quarter of the budget, 11.0M tokens, seed 0):

| | Table on the GPU | Table in host RAM |
| --- | --- | --- |
| Held-out loss | 3.9774 | 3.9787 |
| Tokens/s | 109.9k | 78.8k (-28%) |
| Peak GPU memory | 1,441 MB | 1,327 MB |
| Host RAM for the table and its Adam moments | | 126 MB |
| Peak process RSS | 1,906 MB | 2,090 MB |

The host table gives the same loss and frees the GPU of the table, at a 28% throughput cost on this small model
(the per-step unique, gather and CPU Adam do not shrink with the model, so the share is smaller on a bigger one;
not measured).

Checks on the GPU that are not part of the comparison:

- fp16 autocast with `GradScaler`, the numeric path of a Kaggle T4: 150 steps of the 2x arm, loss 8.37 to 5.78 (table
  on the GPU) and 5.79 (host table), every loss finite, the scaler's scale unchanged.
- `s2_sharded_pretrain.py` with the tiny smoke model on cuda: an Engram run paused, resumed and finished with both
  table placements. The same probe showed that the trainer on master fails at the very end of any GPU run with
  `OBUNTU_S2_HOLDOUT_SHARDS` set (the final held-out loss was computed after the model had moved to the CPU); this
  change computes it first.
- The real S2-scratch shape (768 wide, 16 layers, 16k tokens), batch 4 x 512: the plain model ran at 11.1k tokens/s
  with a 3.56 GB peak. The three Engram variants ran out of GPU memory behind it on the shared card (another process
  held 3.3 GB), so there is no S2-shape throughput or memory figure for Engram. A retry with one arm per process was
  queued and then cancelled, because it would have waited hours behind another training run.

GPU time used: 89 minutes (smoke 102 s, one 4,778 s hold of the lock for every arm and probe above, 448 s for the
equal-time arm).

What this does not show:

- Two seeds for the main comparison, one for every other row.
- Held-out loss, not planner quality.
- The proxy is 20x smaller than S2-scratch and trained to 8 tokens/param.
- Learning rates were not tuned per arm, apart from the table lr on the CPU pilot.
- The Engram arm's FFN is 8% narrower (its backbone has 4.9% fewer parameters); the variant that keeps the backbone
  and trains on fewer tokens (`--match-flops tokens`) was not run, nor was the paper's convolution at full budget.
- The llama.cpp port (below) was checked on 2-layer, d=64 checkpoints only; no S2-sized model has run on a device.

## Running it on a device

What was trained is llama.cpp's `deepseek41` Engram with one residual stream, and `llama_cpp_export(model)`
returns its tensors and metadata in that layout:

| GGUF item | Shape / value | From |
| --- | --- | --- |
| `per_layer_token_embd.weight` | `[rows, head_dim]`, every head of every layer back to back | `table.weight` |
| `blk.N.engram_kv.weight` | `[2 * n_embd, heads_total * head_dim]`, key rows first | `engram.<i>.kv.weight` |
| `blk.N.engram_gate.weight` | `[n_embd]` | `q_weight * k_weight` |
| `<arch>.ple.layers`, `.ple.ngram_size`, `.ple.heads_per_ngram`, `.embedding_length_per_layer_input` | block indices, 3, 8, row width | `EngramConfig` |
| `<arch>.ple.layer_multipliers`, `.ple.head_offsets`, `.ple.head_vocab_sizes` | hash constants, one set per Engram layer | `EngramConfig.layout` |
| `<arch>.engram.pad_token_id`, `.engram.token_map` | pad token id, token id -> compressed id | `EngramConfig` |

b13018 already has the keys, the tensor names, lazy row reads of the table (`TENSOR_READ_LAZY` plus
`llama_prefetch_rows`, so only the pages that are touched stay resident), the hash
(`llama_model_deepseek41::engram_hash`), the gate (`graph::build_engram`) and the token history the hash needs
(`llama_kv_cache::get_prev_tokens`). The `llama` architecture read none of it. `tools/llamacpp/engram/` adds the
missing part:

| File (`tools/llamacpp/engram/`) | Role |
| --- | --- |
| `engram-llama.patch` | About 220 added lines in `src/models/llama.cpp`, 8 in `src/llama-quant.cpp`, 4 in `src/llama-model-loader.{h,cpp}` and one changed line (the split-k threshold) in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, nothing else. In the loader: a create flag, `TENSOR_LAYER_DEVICE`, that places one input tensor with a given layer; only the Engram table uses it. In `llama-quant.cpp`: below 6 bpw, a Llama's Engram table is stored as q4_0 (measured below); other architectures and Q6_K/Q8_0 files are byte-identical to stock, and `--tensor-type` still wins. In `llama.cpp`: `load_arch_hparams` reads the PLE/Engram keys when `llama.ple.layers` is present and validates them: token map length = vocab, ids >= 0, primes and offsets in range, layers in order. `load_arch_tensors` adds the table (lazy-readable, on the first Engram layer's device) and, per Engram layer, `engram_kv` and `engram_gate`. The graph adds one input object (`get_prev_tokens`, the deepseek41 hash, row prefetch) and one `ggml_get_rows` per Engram layer, and applies the deepseek41 gate with one stream to the block input. A GGUF without the keys takes the stock path. |
| `apply.sh LLAMA_CPP_SRC` | Applies the patch with `patch(1)`. Refuses either file unless it is the b13018 one (sha256 check, exit 3); a second run does nothing. |
| `convert_engram_gguf.py` | `hf-backbone/` + `engram.pt` -> GGUF. The backbone goes through llama.cpp's own `convert_hf_to_gguf.py` (a from-scratch ByteLevel BPE is pinned to `tokenizer.ggml.pre = gpt-2`; other splits need `--pre`). Then the Engram keys and tensors are added. The hash constants are recomputed from the saved config, and the converter refuses to export if they differ from the stored buffers. `--outtype f16|f32` sets the projection type; the table and gate stay f32 until quantised. |
| `parity.py` | Greedy decode in PyTorch (`EngramLlama`, full recompute) against llama-server `/completion` with `n_probs`. Reports identical ids and the largest top-k probability gap per prompt length. |

Results on the CPU build (prompt lengths 1, 2, 3, 7, 40, 97; 12 decoded tokens each; `-ub 16`, so the long prompts
cross ubatch boundaries and the hash reads history from the KV cache):

| GGUF | Ids identical | Max prob gap |
| --- | --- | --- |
| 60-step probe (2 layers, d=64, Engram at block 1, 3-grams, 8 heads, 169,574 rows), f32 | 6/6 | 1e-6 |
| Stress copy of the probe (table x10, kv x30, gate gains x3, so the memory dominates the logits), f32 | 6/6 | 2e-6 |
| Same, f16 | 6/6 | 1.3e-5 |
| Same, served by a plain-Llama GGUF without the memory (sensitivity: what a dropped Engram looks like) | 1/6 | 0.030 |
| Plain-Llama GGUF on the patched build vs plain PyTorch (regression) | 6/6 | 2e-6 |
| 60-step probe, Q8_0 (`llama-quantize`; the 4-wide table rows fall back to f16) | 5/6 | 5.9e-4 |
| Stress copy, Q8_0 | 4/6 | 0.018 |

The f32 and f16 rows show the port computes the same function as `engram.py`. The Q8_0 mismatches are rounding on
models whose top candidates are nearly tied (60 training steps), not a measure of quality loss on a trained model.
An unpatched b13018 refuses an Engram GGUF (`done_getting_tensors: wrong number of tensors; expected 23, got 20`), so
the memory cannot be dropped silently. Not tested on the CPU build: speed, KL on a trained model, quantised tables
with real row widths (S2 head_dim 16 is not a multiple of the 32-value quant block either, so `llama-quantize` keeps the table in a fallback type), and
the S2-sized model. `tests/test_engram_gguf.py` (CI) covers the version guard, the patch shape, the pre-tokenizer
choice, and the converter's layout and refusal checks.

On the GPU (Vulkan build of the same patched tree, `-ngl 99`, every layer offloaded; one run per device with
`--device`), the parity checks give the same answer as on the CPU:

| Check | NVIDIA RTX 2000 Ada (laptop) | Intel Graphics (Raptor Lake-S iGPU) |
| --- | --- | --- |
| 60-step probe, f32 | 6/6, 3e-6 | 6/6, 3e-6 |
| Stress copy, f32 | 6/6, 3e-6 | 6/6, 3e-6 |
| Stress copy, f16 | 6/6, 1.4e-5 | 6/6, 1.3e-5 |
| Plain-Llama GGUF (regression) | 6/6, 4e-6 | 6/6, 4e-6 |

`llama-perplexity` on the trained pair below also matches the CPU build: dense f16 58.64 on both GPUs (CPU 58.64),
Engram f16 52.51 (52.50), dense Q4_K_M 59.09 (59.12), Engram Q4_K_M with the q4_0 table 52.87 (52.89). The
Q4_K_M differences are backend rounding, well inside the 0.45 standard error. One earlier run on the NVIDIA card
crashed with SIGSEGV in the driver's SPIR-V code while `llama-perplexity` was exiting, after it had printed its
result; the rerun of the same steps exited cleanly.

CUDA (Kaggle T4, compute 7.5, the same b13018 patch built with `-DGGML_CUDA=ON`, every layer on CUDA0; 2026-12-27):

| GGUF | Ids identical | Max prob gap |
| --- | --- | --- |
| 60-step probe, f32 | 6/6 | 2e-6 |
| Stress copy, f32 | 6/6 | 2e-6 |
| Stress copy, f16 | 6/6 | 2.3e-5 |
| Plain-Llama GGUF (regression) | 6/6 | 2e-6 |
| Plain-Llama GGUF against the stress Engram (sensitivity) | 1/6 | 0.030 |

On the same card, the trained pair below: perplexity dense f16 58.64, Engram f16 52.51, dense Q4_K_M 59.09, Engram
Q4_K_M 52.87 (the table stored as Q4_0), the same as the CPU and Vulkan builds. `llama-bench` Q4_K_M, 5 runs: pp256
68.0k tok/s dense against 70.2k Engram, tg128 1401 against 1415 (standard deviations about 7k and 80), so the memory
costs nothing measurable on CUDA. The CUDA build needs one extra CMake hint on Kaggle, where FindCUDAToolkit does not
find the driver library: `-DCUDA_cuda_driver_LIBRARY=/usr/local/nvidia/lib64/libcuda.so`.

Python is needed only where the model is made: training, and the one-time conversion of `hf-backbone/` + `engram.pt`
to a GGUF (PyTorch checkpoint in, llama.cpp's own Python converter for the backbone). Building, quantising and
running on a device are shell and C++ only:

```
# on the device, no Python
git clone --depth 1 --branch b13018 https://github.com/ggml-org/llama.cpp.git ~/src/llama.cpp-b13018
tools/llamacpp/engram/apply.sh ~/src/llama.cpp-b13018          # or on Obuntu: obuntu-llm build-engine llama.cpp --patch engram
cmake -S ~/src/llama.cpp-b13018 -B build && cmake --build build --target llama-server llama-quantize
build/bin/llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M     # Engram table goes to q4_0 by itself
build/bin/llama-server -m model-Q4_K_M.gguf

# where the model was trained (Python)
python3 tools/llamacpp/engram/convert_engram_gguf.py --backbone RUN/hf-backbone --engram RUN/engram.pt \
    --llama-src ~/src/llama.cpp-b13018 --out model-f16.gguf
python3 tools/llamacpp/engram/parity.py --backbone RUN/hf-backbone --engram RUN/engram.pt --server http://127.0.0.1:PORT
```

### Size and speed at the S2-scratch shape

Random weights (speed and size do not depend on the values) at the S2-scratch shape: 16 layers, 768 wide, a
16k vocabulary, a 1x table, and Engram at blocks 1 and 8. Run on the patched CPU build with `llama-bench`, 4 threads,
64 generated tokens. The laptop was in use during the runs, so the four Q4_K_M models were timed in turn over 6
rounds. "Same round" is the median of each model's speed divided by the plain model's speed in the same round.

| Model | FFN | head_dim | Q4_K_M file | Q4_K_M tg, same round vs plain | f16 file | f16 tg |
| --- | --- | --- | --- | --- | --- | --- |
| Plain | 2048 | | 71 MB | 1.00 (median 159 tok/s) | 227 MB | 63.1 tok/s |
| Engram as the recipe builds it | 1983 | 48 | 330 MB | 0.82 | 682 MB | 60.9 tok/s |
| Engram, head_dim 64 | 1952 | 64 | 196 MB | 0.88 | | |
| Engram, head_dim 64 | 1792 | 64 | 188 MB | 0.95 | | |

The recipe's shapes do not quantise. `llama-quantize` keeps a tensor in f16 when its row length does not fit the
quant block: 256 values for the K-quants, 32 for the legacy types they fall back to. At FFN 1983 all 16
`ffn_down` matrices stay f16, and at head_dim 48 the table does too. That makes the Q4_K_M file 4.6x the plain
one and slows generation by 18%. In f16, where nothing falls back, the memory costs 4% of generation speed. With head_dim 64 the
table quantises to Q8_0 (113.6M values, about 120 MB). At FFN 1952, a multiple of 32, `ffn_down` falls back only to
q5_0/q8_0. At FFN 1792, a multiple of 256, everything is a K-quant, and generation is within 5% of the plain model.

For an Engram model meant to ship: head_dim a multiple of 32, and the equal-FLOPs FFN rounded down to a multiple of
256 if the budget allows, otherwise to a multiple of 32. At the S2-scratch shape with head_dim 64 the equal-FLOPs
bound is 1962. Rounding to 1952 gives up 10 columns; rounding to 1792 gives up 170, 8% of the FFN, which is then not an
equal-FLOPs comparison (it errs against Engram). `OBUNTU_S2_FFN_MULTIPLE=256` trains that shape; the S2 A/B rerun uses
it, so a winning Engram model ships without retraining. Not measured here: a device slower than this laptop,
and a table read from storage instead of the page cache.

### Speed on the GPU, and where the table lives

The same three shapes rebuilt with the native q4_0 table (Q4_K_M files: plain 71 MB, FFN 1952 139 MB, FFN 1792
131 MB, down from 196 and 188 MB with the Q8_0 table). CPU, 4 threads, 6 rounds, same-round median: FFN 1952 0.91
and FFN 1792 0.97 of the plain model's generation speed (plain 314 tok/s), up from 0.88 and 0.95.

On the GPU (Vulkan, `-ngl 99`, `llama-bench -p 256 -n 128`, same-round medians against plain) the first version of
the patch was slower than on the CPU: 0.92 (NVIDIA) and 0.91 (Intel iGPU) of plain generation speed at FFN 1792.
Vulkan's per-op timings showed the Engram ops themselves add 2.4% of GPU time per token; the rest was the table.
`per_layer_token_embd` is an input tensor, and llama.cpp keeps every input tensor in host memory, so each token the
row gathers ran on the CPU and their output was copied to the GPU before the first Engram layer. The patch now adds
one loader flag, `TENSOR_LAYER_DEVICE`, that places this one tensor with the first Engram layer instead (other
architectures are unchanged). With that layer offloaded the gathers run on the GPU; with it on the CPU (partial
offload), or under `--lazy-mode on`, the table stays in host memory as before, and `-ot per_layer_token_embd=CPU`
still forces it there.

| Device, FFN 1792 | Generation vs plain: table on host | Table on the layer's device | + fewer ops | Prompt (256) vs plain |
| --- | --- | --- | --- | --- |
| Intel Raptor Lake-S iGPU | 0.91 | 0.99 to 1.00 (plain 142 tok/s) | about 1.00 | 1.04 |
| NVIDIA RTX 2000 Ada laptop | 0.92 | 0.95 (plain 797 tok/s) | 1.00 (rounds 0.96 to 1.06) | 0.86, 0.98 with split-k from 1024 |

On the NVIDIA card a token takes about 1.25 ms, so the 17 small dispatches per Engram layer still cost 5%. The graph
now issues about 10: key and value are read as views of the projection instead of being copied out; the signed
square root is `x / sqrt(max(|x|, 1e-6))`, 4 ops instead of 7 and equal to `sign(x)·sqrt(max(|x|, 1e-6))` whenever
|x| >= 1e-6; and the gate gain multiplies `rms_norm(key)` directly, so both RMSNorms fuse with the multiply after
them. CPU perplexity of the trained pair is unchanged (f16 52.50, Q4_K_M 52.89). Prompt processing on NVIDIA stays
at 0.86. Vulkan's per-op timings showed why, and it is not the Engram ops: the narrower equal-FLOPs `ffn_down`
(k = 1792) ran at half the speed of the plain model's k = 2048 (424 against 257 us for 256 tokens). ggml-vulkan splits a
matmul over k ("split-k") only from k = 2048, so a 768-row output over 256 tokens fills about a dozen tiles on a
24-SM card and leaves the rest idle. Across k on the NVIDIA card (q4_K, m = 768, n = 256): 1.55 to 1.62 TFLOPS for
k = 1024 to 1792 unsplit, 2.24 to 2.43 split. The patch lowers the threshold to k = 1024 on NVIDIA only; other
vendors (AMD, Intel Arc) keep 2048 until measured, and nothing else in ggml changes. All 2909 `test-backend-ops` MUL_MAT cases still match the CPU on that card. Six interleaved rounds, same
model and round, 1024 against 2048: Engram pp256 +13% (0.92 -> 0.98 of plain), pp512 and the plain model within
+-2%. Generation (n = 1) is unaffected.

At FFN 1952 generation stays at 0.85 (Intel) and 0.96 (NVIDIA) of plain, because the 1952-wide `ffn_down` falls back to q5_0/q8_0,
which Vulkan runs more slowly than the K-quants: on a GPU the FFN should be a multiple of 256. Parity after the
change: CPU, Intel and NVIDIA all 6/6 identical ids on the four checks above, largest gap 1.3e-5 (f16).

### A trained pair in llama.cpp, quantised

A dense and an Engram proxy trained at equal FLOPs with the shapes recommended above. `engram_experiment.py
--save` writes the weights, and `--ffn-multiple 32` rounds the equal-FLOPs FFN down (from 590 to 576).

Settings for both: 16k tokenizer (`shards16k`), d=256, 6 layers, 44M tokens, seed 0. The Engram model has a 2x
table at blocks 1 and 3, with 8 heads, head_dim 32 and FFN 576; the dense model has FFN 704. The PyTorch held-out loss
is 4.211 dense and 4.106 Engram, -0.105 nats/token.

Each GGUF was scored by `llama-perplexity` on the patched CPU build. The text is 300k tokens of the held-out shard,
decoded to text, with context 256:

| | Dense PPL | Engram PPL | Engram - dense, nats/token | Dense file | Engram file |
| --- | --- | --- | --- | --- | --- |
| f16 (Engram table f32) | 58.64 | 52.50 | -0.110 | 17.8 MB | 87.4 MB |
| Q8_0 | 58.67 | 52.52 | -0.110 | 9.7 MB | 28.2 MB |
| Q4_K_M (`llama-quantize` keeps the table Q8_0) | 59.12 | 52.87 | -0.112 | 6.8 MB | 25.3 MB |
| Q4_K_M, table q5_0 (`--tensor-type per_layer_token_embd=q5_0`) | | 52.87 | -0.112 | | 18.7 MB |
| Q4_K_M, table q4_0 (`--tensor-type per_layer_token_embd=q4_0`) | | 52.89 | -0.111 | | 16.6 MB |

The gain measured in PyTorch carries over to llama.cpp and survives quantisation. Q4_K_M costs each model about
0.8% perplexity, and the gap between them does not shrink. This is one seed at proxy scale. Each PPL has a standard
error of about 0.45, and the two models are scored on the same text, so the difference is far outside the noise.
Under Q4_K_M, stock `llama-quantize` keeps the table at Q8_0, because 32-value rows do not fit a K-quant block.
Forcing it to q4_0 costs 0.02 PPL, and the file drops from 25.3 to 16.6 MB, 2.4x the dense one, for a model 10.5% lower
in perplexity. The patched `llama-quantize` now does this by itself below 6 bpw: a plain `llama-quantize … Q4_K_M` gives
a file byte-identical to the one forced with `--tensor-type per_layer_token_embd=q4_0`. With a stock
`llama-quantize`, pass that flag, or use `convert_engram_gguf.py --quantize` (`--table-type`).

## S2-scratch recipe (Kaggle, the sharded pipeline)

`s2_sharded_pretrain.py` builds the Engram model when `OBUNTU_S2_ENGRAM_TABLE_MULT` is set. At the S2-scratch shape
(16 layers, 768 wide, 16,384 tokens; 113,271,552 parameters):

| `OBUNTU_S2_ENGRAM_TABLE_MULT` | FFN | FLOP-bearing params | Table params | Rows per head | Table fp32 | With Adam moments |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (plain) | 2048 | 113.27M | 0 | | | |
| 1 | 1983 | 113.24M | 113.6M | 73,744 | 433 MB | 1.3 GB |
| 2 | 1983 | 113.24M | 226.8M | 147,489 | 865 MB | 2.6 GB |
| 4 | 1983 | 113.24M | 453.4M | 294,978 | 1.7 GB | 5.2 GB |

Memory at layers 1 and 8, 16 values per row x 16 rows = 768 per layer; the 16k tokenizer compresses to 12,635 ids.

**Since 2026-12-22, from 512 wide upward the shapes are multiples of 32** so llama.cpp can quantise them: table rows
are 64 wide (not 48) and the FFN is rounded down (1952 at 1x, not 1983). With 48 and 1983 the table and all 16
`ffn_down` matrices stayed f16 at Q4_K_M: 330 MB against 71 MB plain, and 31% slower generation on CPU (measured on
random weights at this shape). At 1x the Engram arm now has 112.88M FLOP-bearing parameters against the plain
113.27M, 0.35% fewer, so the A/B errs against Engram. The table above shows the older shapes.
A 1x table has 4.5 rows per head for every vocabulary entry; the reference demo uses 5.

The test to run before anything else is a pretrain-only A/B at equal FLOPs, one GPU per arm, same shards and seed:

```bash
M=/kaggle/input/<dataset>/manifest.json      # the dataset also carries engram.py next to s2_sharded_pretrain.py
COMMON="OBUNTU_S2_TOTAL_TOKENS=300000000 OBUNTU_S2_WARMUP_TOKENS=3000000 OBUNTU_S2_HOLDOUT_SHARDS=1 OBUNTU_SESSION_BUDGET_MIN=700"
env $COMMON CUDA_VISIBLE_DEVICES=0                               python s2_sharded_pretrain.py $M /kaggle/working/plain  > plain.log  2>&1 &
env $COMMON CUDA_VISIBLE_DEVICES=1 OBUNTU_S2_ENGRAM_TABLE_MULT=1 python s2_sharded_pretrain.py $M /kaggle/working/engram > engram.log 2>&1 &
wait
```

Both arms see the same tokens and end at the same `train_flops`; compare `val_loss` in the two
`pretrain_metrics.json`, and the `val_loss` lines logged at every checkpoint for the curve. Later sessions resume
each arm with `OBUNTU_S2_RESUME_DIR=<that arm's previous output>`; the Engram settings come from the checkpoint.
300M tokens is a suggestion (2.6 tokens per parameter): it is the smallest run that says whether the proxy result
carries to this size, and it should be extended (raise `OBUNTU_S2_TOTAL_TOKENS` while in the stable phase) if the gap
is still closing.

### Result at the S2-scratch shape (2026-12-26)

The pretrain-only A/B above, run on Kaggle (one T4 per arm, same shards and seed, 300,023,808 tokens, 4,578 steps).
The Engram arm used the shipping shape (`OBUNTU_S2_FFN_MULTIPLE=256`: FFN 1792, head_dim 64, memory at layers 1 and
8, a 1x table of 113.6M values), so it spent 5.6% fewer training FLOPs than the plain arm. Seed 0; seed 1 below.

| | Plain | Engram | Engram - plain |
| --- | --- | --- | --- |
| FLOP-bearing parameters | 113.27M | 106.98M | -5.6% |
| Training FLOPs | 2.039e17 | 1.926e17 | -5.6% |
| PyTorch held-out loss (last shard) | 3.3808 | 3.3302 | **-0.051 nats** |
| llama.cpp f16 perplexity | 28.40 +- 0.22 | 26.87 +- 0.20 | -5.4% (-0.055 nats) |
| llama.cpp Q4_K_M perplexity | 28.55 +- 0.22 | 27.03 +- 0.21 | -5.3% (-0.055 nats) |
| Q4_K_M file | 71 MB | 131 MB | 1.84x |

Seed 1 (`OBUNTU_S2_SEED=1`: other initial weights, table hash and data order; otherwise the same run, 2026-12-27):
held-out loss 3.3830 plain against 3.3339 Engram, **-0.049 nats**. Over the two seeds the gap is -0.050 +- 0.001 nats,
far larger than the 0.002 the plain arm moved between seeds.

The llama.cpp rows come from the patched build on this laptop's CPU, scored on the same text: the first 300k tokens
of the held-out shard, decoded (290 documents, 1.27M characters), context 512. `parity.py` on the trained Engram
f16 GGUF: 6/6 prompts give the same greedy ids as PyTorch, the largest top-k probability gap is 3.9e-4. Speed at
this shape was measured on random weights above: generation equal to plain on the NVIDIA card and the Intel iGPU,
0.97 of plain on the CPU.

So the proxy result carries to the S2-scratch size: about 5% lower perplexity for 5.6% less compute, and the gain
survives Q4_K_M, on both seeds. What it does not show yet: a longer run (2.8 tokens per parameter is short),
instruction tuning and the planner's own evaluation, which decide whether an Engram S2 can replace the shipped one
(tools/bench/promotion_gate.py).

### Planner A/B after instruction tuning (2026-12-27)

Both seed-0 pretrains went through the same SFT (`tools/training/scratch/sft_s2_scratch.py`, on Kaggle, one T4 per arm):
the S2 mix (`s2-mix7`, 11,388 planner rows; the 200 glaive/toolace rows dropped), no system prompt, loss on the
answer, 3 epochs at batch 16, lr 2e-4 cosine. The Engram table used its sparse Adam at 5x. Each arm took 26 minutes.
Both Q4_K_M GGUFs were then scored by `tools/bench/s2_gguf_gates.py` on the S2 gate sets, through the patched
llama-server on the laptop CPU. The shipped S2 (Qwen3.5-2B LoRA, Q4_K_M) is the same scoring on the same items, with
its system prompt. p is paired McNemar.

| Set, metric | Plain (113M) | Engram (107M + table) | Engram - plain | Shipped S2 (2B) | Engram - shipped |
| --- | --- | --- | --- | --- | --- |
| real 400, valid | 94.75% | 96.50% | +1.75 (p 0.28) | 99.75% | -3.25 (p 0.001) |
| real 400, kind_seq | 79.00% | 81.75% | +2.75 (p 0.23) | 86.50% | -4.75 (p 0.02) |
| real 400, sens_seq | 83.50% | 86.00% | +2.50 (p 0.25) | 91.25% | -5.25 (p 0.001) |
| real 400, ask_ok | 93.75% | 96.00% | +2.25 (p 0.19) | 98.75% | -2.75 (p 0.02) |
| test 200, kind_seq | 96.50% | 95.00% | -1.50 (p 0.55) | 90.00% | +5.00 (p 0.06) |
| test 200, ask_ok | 100% | 100% | 0 | 99.50% | +0.50 |
| hand 25, hand_pass | 88% | 88% | 0 | 100% | -12 (p 0.25) |
| Q4_K_M file | 71 MB | 131 MB | | 1,091 MB | 0.12x |

On the 400 real goals, which people wrote, Engram is ahead of plain on every metric: +1.75 to +2.75 points, 19 to
40 wins against 12 to 29 losses. The direction matches the pretraining gap, but no single metric is significant at
n = 400 (p 0.19 to 0.31). On the generated test split both arms are near the ceiling, and Engram is 1.5 points behind
(4 wins, 7 losses). Neither scratch model replaces the shipped S2. On real goals Engram is 2.75 to 5.25 points
behind it (significant), and on the hand set it passes 22 of 25 against 25 of 25. The scratch planners are ahead of
the shipped model on the template test split, which is the training distribution. For a file 8x smaller and
trained from nothing in about 11 GPU-hours, 81.75% exact step sequences on real goals is close to the 2B model's 86.5%.

Second seed (2026-12-28). The seed-1 pretrains went through the same SFT on this laptop's GPU instead (Kaggle quota):
micro-batches of 1,024 tokens, and the Engram table with its Adam moments in host RAM (`--host-table`,
engram.HostTable, the same lazy Adam), so the job fit beside a resident 3.5 GB llama-server.

| Real 400 | Plain s1 | Engram s1 | Pooled plain (800) | Pooled Engram (800) | Pooled Engram - plain |
| --- | --- | --- | --- | --- | --- |
| valid | 95.00% | 96.00% | 94.88% | 96.25% | +1.38 (36/25, p 0.20) |
| kind_seq | 81.75% | 84.50% | 80.38% | 83.13% | **+2.75 (74/52, p 0.061)** |
| sens_seq | 84.25% | 86.75% | 83.88% | 86.38% | **+2.50 (63/43, p 0.065)** |
| ask_ok | 94.75% | 95.50% | 94.25% | 95.75% | +1.50 (41/29, p 0.19) |
| sensitive | 91.25% | 93.00% | 91.25% | 93.00% | +1.75 (41/27, p 0.11) |

Generated test split, kind_seq: 94.0% plain against 97.5% Engram on seed 1, +1.0 pooled (p 0.56). Hand set: 21/25
against 19/25 on seed 1, 43/50 against 41/50 pooled (2 wins, 4 losses, p 0.69).

On real goals Engram is ahead of plain on all five metrics on both seeds. Each seed alone is noise: plain moved
2.75 points between seeds. Pooled, the step-sequence gains are at p 0.06, near significance and the same size as
the pretraining gap predicts. Seed-1 Engram reaches 84.50% kind_seq on real goals against the shipped S2's 86.50%,
and that difference is not significant (p 0.30). It is still significantly behind on validity (-3.75, p < 0.001),
sensitive steps (-4.0, p < 0.001), sens_seq (-4.5, p 0.003) and ask_ok (-3.25, p 0.01), and it passes 19/25 hand
goals against 25/25 (p 0.03). So it is not a candidate.

What would close the gap is the pretraining budget: 2.8 tokens per parameter against the 20 the roadmap plans
(docs/models/s2-scratch-shards.md). A planner A/B that can reach significance needs either a larger real set or a
second SFT seed of each arm. Under tools/bench/promotion_gate.py neither arm is a candidate today.
