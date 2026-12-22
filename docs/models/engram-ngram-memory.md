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
| llama.cpp checkout b13018: `src/models/deepseek41.cpp` (`engram_hash`, `build_engram`, the tensors), `conversion/deepseek41.py`, `src/llama-kv-cache.cpp` (`get_prev_tokens`), `src/models/qwen4exp.cpp`, `src/models/gemma3n.cpp` | The Engram code paths | `tests/test_engram.py` ports `engram_hash` (uint64) and `build_engram` to Python and checks them against `engram.py` on the tensors `llama_cpp_export` writes. No GGUF was written and nothing was run in llama.cpp. |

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
- Nothing was exported or run in llama.cpp, and a quantised table was not tried.

## Running it on a device

Nothing here has run in llama.cpp. What was trained is llama.cpp's `deepseek41` Engram with one residual stream, and
`llama_cpp_export(model)` returns its tensors and metadata in that layout:

| GGUF item | Shape / value | From |
| --- | --- | --- |
| `per_layer_token_embd.weight` | `[rows, head_dim]`, every head of every layer back to back | `table.weight` |
| `blk.N.engram_kv.weight` | `[2 * n_embd, heads_total * head_dim]`, key rows first | `engram.<i>.kv.weight` |
| `blk.N.engram_gate.weight` | `[n_embd]` | `q_weight * k_weight` |
| `<arch>.ple.layers`, `.ple.ngram_size`, `.ple.heads_per_ngram`, `.embedding_length_per_layer_input` | block indices, 3, 8, row width | `EngramConfig` |
| `<arch>.ple.layer_multipliers`, `.ple.head_offsets`, `.ple.head_vocab_sizes` | hash constants, one set per Engram layer | `EngramConfig.layout` |
| `<arch>.engram.pad_token_id`, `.engram.token_map` | pad token id, token id -> compressed id | `EngramConfig` |

Already in the b13018 checkout: these keys and tensor names with their `gguf-py` writer methods, lazy row reads of
the table (`TENSOR_READ_LAZY` plus `llama_prefetch_rows`, so only touched pages are resident), the hash
(`llama_model_deepseek41::engram_hash`), the gate (`graph::build_engram`) and the token history the hash needs
(`llama_kv_cache::get_prev_tokens`, in the stock KV cache). Two Engram layers with 3-grams and 8 heads fit its limits
(6 of 8 multipliers, 32 of 64 heads).

Missing: the `llama` architecture reads none of it. The addition is
1. `src/models/llama.cpp` `load_arch_hparams`: when `llama.ple.layers` is present, read the keys above (the block at
   `deepseek41.cpp:84-127`, moved to a shared helper);
2. `load_arch_tensors`: `per_layer_tok_embd` (lazy) and, per Engram layer, `engram_kv` and `engram_gate`;
3. the graph: one input object that calls `get_prev_tokens` and `engram_hash` and sets the row ids, a
   `ggml_get_rows` per Engram layer, and `build_engram` with `hc = 1` on the block input (both functions are members
   of the `deepseek41` classes today and need hoisting);
4. `convert_hf_to_gguf.py`: write the metadata and tensors from `hf-backbone/` + `engram.pt`.

That is roughly 200 lines of C++ and 60 of Python (estimate; not started). An ONNX graph is also possible, since
opset 18 has `BitwiseXor` and int64 `Mul`/`Mod`, but our language models ship as GGUF.

Two things to settle before shipping, neither measured here:
- File size. The table is the larger part of the model: at the S2-scratch shape a 1x table is 113.6M values, 217 MB
  in bf16 against roughly 70 MB for the Q4 dense weights (estimate). llama.cpp can gather rows from a quantised
  tensor; whether the gain survives 8- or 4-bit rows is untested.
- Speed. Per token the memory costs 32 row reads and two 768 x 1536 products at the S2-scratch shape, and the FFN is
  narrower by the same number of multiplications, so FLOPs per token do not rise. Reading rows from a memory-mapped
  file on a small device has not been timed.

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

What the recipe does not give yet: an Engram run ends in `hf-backbone/` + `engram.pt`, and the SFT stage, the GGUF
export and llama.cpp do not read the memory. That work is only worth doing if the A/B above is positive.
