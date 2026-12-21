# Obuntu training systems deep dive: kernels, memory algorithms, data movement, and how big we can train on this machine

Date: 2026-12-20. Repo state: `208e40a`. Read-only review: nothing was trained or launched for it. Hardware facts are from the development laptop (RTX 2000 Ada 8 GB, 62 GiB RAM).

This builds on `docs/models/efficiency-roadmap.md` (called **ER** below) and does not repeat it. ER §6 already lists A1–A12 (bf16 gate, DDP, logits only where labels are, GRPO batching, one processor call per sample, DataLoader workers, multi-query per screen, pre-packed shards, packing, compile/fused/TF32, fp16 features, channels_last). This document references those by ID and goes one level deeper.

Labels used throughout:

- **[V]** verified this session against a primary source (arXiv abs page, official README/docs, PyTorch source);
- **[M]** measured on this machine this session (read-only tools);
- **[E]** my estimate, with the arithmetic shown;
- **[NV]** not verified.

---

## A. Hardware fact sheet

### A.1 Laptop (measured with `nvidia-smi -q`, `lscpu`, `free`, `lsblk`, `/sys/bus/pci`, `/proc/meminfo`)

| Item | Value | Source |
|---|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation Laptop GPU, AD107GLM, Ada Lovelace, sm_89 | [M] `nvidia-smi -q`, `lspci` |
| SMs / cores | 3072 CUDA cores (= 24 SMs at 128 per SM), 96 4th-gen tensor cores | [V] NVIDIA laptop line card; SM count is arithmetic |
| VRAM | 8188 MiB total, 331 MiB reserved by the driver; GDDR6, 128-bit, **256 GB/s** | [M] total/reserved; [V] bus and bandwidth (NVIDIA) |
| VRAM in use by others at measurement time | **3789 MiB used, 4070 MiB free**: `llama-server` 3324 MiB, a python process 302 MiB, plus Hyprland | [M] |
| Clocks | Max SM 3105 MHz, memory 8001 MHz. Under load at measurement: SM **1770 MHz**, P3 | [M] |
| **Power limit** | **Enforced 30.00 W.** Default 60 W, max 97 W. "SW Power Cap: Active". SW thermal slowdown counter ≈ 4.57e9 µs (~53 days cumulative) | [M] `nvidia-smi -q -d POWER,PERFORMANCE` |
| Power context | AC online, `powerprofilesctl` = **balanced**, `nvidia-powerd` active, GPU at 71 °C, drawing 29.3 W of the 30 W cap | [M] |
| Tensor peak | NVIDIA publishes 232 "AI TOPS" (FP8 with sparsity). That implies ~116 dense FP8 and **~58 dense FP16/BF16 TFLOPS at full boost**. NVIDIA does not publish the dense figure. At a 30 W cap the real ceiling is far lower. | [V] 232 TOPS; [E] the rest |
| FP32 | 14.5 TFLOPS (boost) | [V] |
| PCIe (GPU) | **Gen4 x8**: 16 GT/s × 8 = ~15.75 GB/s theoretical per direction. Expect ~12–13 GB/s pinned and ~5–8 GB/s pageable. | [M] link from `/sys/bus/pci/.../current_link_*`; [E] achievable rates, which task D1 measures |
| BAR1 | 8192 MiB (Resizable BAR covers all of VRAM) | [M] |
| CPU | i7-13850HX, 20 cores (8P + 12E) / 28 threads, up to 5.3 GHz, 30 MiB L3, **AVX2 + AVX-VNNI, no AVX-512** | [M] `lscpu` |
| RAM | 62.5 GiB (65,513,968 kB); MemAvailable 41.6 GB at measurement; swap 24 GiB (zram 16 G plus a file) | [M] |
| RAM bandwidth | DDR5. Speed unknown because `dmidecode` needs root. Dual-channel DDR5-5600 would be ~90 GB/s theoretical. | [NV] |
| NVMe | `nvme0n1` Crucial P310 2 TB (DRAM-less, Gen4 x4, root FS, **LUKS-encrypted**, 1.3 TB free); `nvme1n1` Samsung PM9A1 512 GB (Gen4 x4, exFAT/vfat, not the root FS) | [M] |
| `/tmp` | tmpfs, 32 GB | [M] |
| Locked-memory limit | `ulimit -l` = 8192 kB. CUDA pinned memory (`cudaHostAlloc`) is not normally bound by RLIMIT_MEMLOCK. | [M] limit; [NV] interaction |
| Job wrapper | `tools/training/scratch/gpu_wait.sh` runs jobs with `nice 19`, `ionice -c3`, `OMP_NUM_THREADS=4`, ≤6 threads, and waits for ≥1536 MiB free | [M] code |

**Calibration points from local logs [M]:**

- `obuntu-enc` MLM (25M, seq 128): 21,100 tok/s, 4.3 GB peak. That is 6 × 25e6 × 21,100 ≈ **3.2 TFLOP/s** of model FLOPs: small matmuls, launch-bound.
- S2 LoRA on Qwen3.5-2B (`~/obuntu-models/s2-r*/train_log.jsonl`): **~850 tok/s, 4.9–5.0 GB peak, gpu_util 100%**. LoRA with checkpointing costs about 6 × N per token (forward, recompute, backward-dX):
  - counting all 2B params: 6 × 2e9 × 850 ≈ **10 TFLOP/s**;
  - counting ~1.5B non-embedding params: ≈ **7.7 TFLOP/s** [E].
  - The power state during those runs is unknown.
- Working assumption for the rest of this document: **~8 TFLOP/s effective** for ≥0.5B models on the laptop at the current cap, and ~3 TFLOP/s for ≤30M models [E].

**Two findings that matter more than any kernel:**

1. **The GPU is power-capped at 30 W, half its 60 W default**, on AC under the "balanced" profile with `nvidia-powerd` (Dynamic Boost) active.
   - Matmul throughput on a power-limited GPU scales roughly with clock. It was running at 1770 MHz against a 3105 MHz max.
   - Running training under the `performance` profile, or with a dGPU-favouring vendor mode, may raise the cap toward 60 W or more. That could be worth more than every kernel below combined [E].
   - It is unverified that the profile changes the cap on this model. Check with `nvidia-smi -q -d POWER` after `powerprofilesctl set performance`; this needs the user and is not a GPU job.
2. **The GPU is shared.** With `llama-server` resident, only ~4 GB is free. Every "max size" figure in §C assumes the inference engines are stopped during training, which leaves ~7.3 GiB of free VRAM and ~6.5 GB as a practical ceiling [E]. Otherwise halve the figures.

### A.2 Kaggle

| Item | T4 (sm_75) | P100 (sm_60) | Source |
|---|---|---|---|
| Peak | 65 TFLOPS FP16 tensor (mixed), 8.1 FP32, 130 INT8 TOPS; no bf16, no TF32 | 18.7 FP16 / 9.3 FP32, **no tensor cores** | [V] NVIDIA datasheets |
| Memory BW | **300 GB/s** (not 320) | 732 GB/s | [V] |
| Power | 70 W (throttles under sustained load) | 250 W | [V] |
| Host link | PCIe Gen3 x16 (~12 GB/s practical) | Gen3 x16 | [V] link; [E] practical |
| 2×T4 P2P | A third-party report says `can_device_access_peer(0,1) == False`, so NCCL traffic goes through host memory | — | [NV] |
| RAM / session | ~30 GB, 12 h, 2 concurrent sessions (from the brief) | | [NV] here |

---

## B. Findings per topic

### B.1 Kernels

#### Per-arch support matrix [V]

| Kernel / library | sm_89 (laptop) | sm_75 (T4) | sm_60 (P100) | Source |
|---|---|---|---|---|
| FlashAttention-2 (Dao-AILab) | Yes | **No.** A separate repo, `ssiu/flash-attention-turing`, has fwd+bwd, head dim 64/96/128, causal, GQA, varlen; no dropout; different API | No | FA2 2307.08691; README |
| FlashAttention-3 | No (Hopper only); FA4 is Hopper/Blackwell | No | No | 2407.08608 |
| PyTorch SDPA, flash backend | Yes (sm_80–121) | **No** | No | `aten/.../sdp_utils.cpp` |
| PyTorch SDPA, mem-efficient (cutlass) | Yes | **Yes: the fast path on T4** | Yes | same |
| PyTorch SDPA, cuDNN | Yes (sm_80+) | No | No | same |
| SDPA `enable_gqa=True` | flash + math only | **math only**, so on T4 GQA silently falls to the O(T²)-memory math kernel unless K/V are expanded first | math | PyTorch SDPA docs |
| xFormers `memory_efficient_attention` | Yes | Yes (cc ≥ 6.0) | Yes | xformers `ops/fmha.py`. The current README moves kernels into an `mslk` package and needs torch ≥ 2.10; check with `python -m xformers.info` |
| Triton | Full: bf16 and **fp8 (`fp8e4nv` needs sm_89+)** | **Best effort.** Since Triton 3.3 (PR #5066), `tl.dot` on <sm_80 uses **FMA, not tensor cores** | Unsupported | Triton README; PR #5066 |
| Liger Kernel (Triton) | Yes | Runs, but its matmul-bearing kernels (FLCE) lose tensor cores. Known fp16/GradScaler bugs: #1534, #1536, #1606, **#1697** (fused-linear losses other than FLCE give wrong gradients under GradScaler), #1709; GroupNorm backward fails to compile on Turing (#1883); FLCE bf16 on pre-Ampere fixed in #1316 | No | 2410.10989; GitHub issues |
| Cut Cross-Entropy (apple/ml-cross-entropy) | Yes (Triton path needs Ampere+) | Only `impl="torch_compile"`, which uses much more memory (~16 GB vs ~1.2 GB in their A100 benchmark) | `torch_compile` impl only, if inductor works | 2411.09009; README |
| torchao float8 training | Needs `torch._scaled_mm`, cc ≥ 8.9, so **yes on Ada**. Rowwise on sm_89 reportedly needs torch ≥ 2.7 [NV] | No | No | torchao docs |
| Transformer Engine FP8 | Yes; Ada since TE 0.7 (CUDA 12.1+, cuBLAS 12.1.3+) | No | No | TE release notes |
| bitsandbytes 8-bit optim / NF4 | Yes | Yes (cc ≥ 6.0); LLM.int8 needs ≥ 7.5 | 8-bit/NF4 only with a CUDA 12.4–12.6 wheel. **cu128 wheels start at sm70 and cu13x at sm75** | bnb install docs |
| Marlin (int4 inference GEMM) | Yes (sm_80+) | No | No | 2408.11743; IST-DASLab/marlin |
| Unsloth | Yes | Yes (cc ≥ 7.0, but Triton is FMA-only on T4) | "Works, slow" on GTX 10xx | unsloth docs |
| torch fused AdamW (`fused=True`) | Yes | Yes | Yes | PyTorch docs (default is foreach, not fused) |
| nvJPEG `torchvision.io.decode_jpeg(device="cuda")` | Yes | Yes | Yes. Beta, batched list input is faster; **torchvision decode is deprecated since 0.29 in favour of TorchCodec ≥ 0.16** | torchvision docs |
| NVIDIA DALI | Yes | Yes | cuda120 build only (cuda130 needs sm_75+) | DALI docs |

#### What each kernel buys us

All gains below are [E] unless stated.

1. **Attention.** The paths in our code today:
   - `scratch/model.py:131` passes a float additive mask (`attn_mask=bias`, the key-padding bias built at `:186`) to SDPA even when nothing is padded. A float mask rules out the flash backend, so on Ada it runs mem-efficient.
     - Web MLM batches are all-real (`pretrain_mlm.py:98-100`), so they could pass `attn_mask=None` and get flash.
     - At seq 128 and d384, attention is a small share of FLOPs. Expected gain is a few % at best; measure (D11).
   - `grounder_scratch_train.py:128` and `stt_scratch_train.py:133` use `nn.MultiheadAttention`. With `need_weights=False` it can take the fused SDPA path, but only in specific conditions (inference fast path); in training it calls `F.multi_head_attention_forward`, which uses SDPA internally [NV for torch 2.14].
   - HF Llama/Qwen on T4 (S2-scratch GQA 12/4, actor-lite Qwen3 GQA): if transformers routes to SDPA with `enable_gqa=True`, **T4 falls to the math backend**: O(T²) memory and no fused kernel.
     - Whether transformers 5.27 sets `enable_gqa` on CUDA is [NV]. Force-check it with `torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])` around one forward; it raises if the efficient kernel is not eligible (D5).
   - FA2 for the actor VLMs on the laptop: Qwen2.5-VL-style vision towers use variable-length windows (`cu_seqlens`), and FA2 varlen is their natural kernel.
     - Building FA2 against torch 2.14 + cu130 is the risk; there is no system CUDA toolkit (`s2-requirements.txt` notes the glibc clash).
     - The HF `kernels` hub path (`use_kernels=`, explicitly `False` at `grpo_ground.py:202`) may provide prebuilt FA kernels [NV]. Measure vision-tower step time with sdpa vs FA2 (D9).
2. **Fused or cut cross-entropy.**
   - `train_s2.py:140-155` already chunks and checkpoints lm_head + CE on labelled positions only. Liger FLCE / Cut-CE would remove the **recompute of the lm_head forward** in backward.
   - lm_head is 2 × 2048 × 248k ≈ 1 GFLOP per labelled token, against ~12 GFLOP per token for the body under LoRA + checkpointing. Only answer tokens hit the head, so the saving is ≤ ~5% of step time on S2 [E].
   - The bigger win is on the Kaggle scripts that still build full-vocabulary logits (ER A3: `actor_text_lite_train.py:136`, `actor_vision_lite_train.py:236`). There, plain `logits_to_keep` / mask-before-head is enough. Neither Liger nor CCE is needed, and on T4 both are risky (FMA Triton, GradScaler bugs).
3. **Liger fused RMSNorm / RoPE / SwiGLU.**
   - Paper: ~20% throughput and ~60% memory on Llama-3-8B, 8×A100 [V]. The memory part mostly comes from FLCE.
   - For Qwen3.5 (Gated-DeltaNet hybrid) Liger has no patch: [NV] that `apply_liger_kernel_to_qwen3_5` exists.
   - For Qwen3-0.6B (actor-lite) and Qwen2.5-VL / GUI-Owl it has patches [NV which models in the current release].
   - Use only on the laptop (sm_89), never on T4.
   - **Measured on the laptop (RTX 2000 Ada, torch 2.14 cu130, liger-kernel 0.8.7, Qwen3-0.6B LoRA r16, bf16, 2 x 1024 tokens, 100 steps after 20 warmup, GPU shared):** the Liger patch exists for qwen2, qwen3, qwen3_vl and qwen3_5 (so the "no Qwen3.5 patch" note above is out of date; the qwen3_vl patch ignores `swiglu`). RMSNorm/RoPE/SwiGLU: +2% tok/s (within noise), no memory change. Fused-linear-CE: -12% peak memory but ~20% slower than the existing chunked CE. FlashAttention-2 from a prebuilt HF Hub kernel (`kernels-community/flash-attn2` v4, no source build): +15% tok/s, same memory. So FA2 is on by default (`--attn auto`) and Liger is opt-in (`--fused-kernels norm|all`). Helper: `tools/training/fused_kernels.py`; benchmark: `tools/training/bench/bench_fused_kernels.py`.
4. **`torch.compile` (inductor).**
   - Fuses elementwise ops (norms, activations, residual adds, RoPE, the AdamW step with `fused` or compiled optimiser). Matmuls stay cuBLAS unless `max-autotune`.
   - Largest relative gain is on our tiny models (enc 25M, grounder 26M, STT 30M, OCR 1.4M), which are launch- and bandwidth-bound: 3.2 TFLOP/s measured vs a ~58 TFLOPS peak.
   - Pitfalls:
     - (a) Recompiles on every new shape, so pad to a few bucket lengths (MLM domain batches are variable-length, `pretrain_mlm.py:102-110`); use `dynamic=False` + buckets or `mark_dynamic`.
     - (b) `float(loss)` inside the compiled region breaks graphs. Keep logging outside.
     - (c) **P100: Triton is unsupported, so inductor fails** [V for Triton; the exact PyTorch error is NV]. Gate on cc ≥ 7.0, and don't use `max-autotune` on T4 (Triton matmul templates are FMA-only there).
     - (d) HF + PEFT + gradient checkpointing compiles with many graph breaks; gains are uncertain. Try `torch.compile` on the decoder layer modules only, not the whole PEFT model.
5. **CUDA graphs** (`mode="reduce-overhead"`) [V constraints]:
   - Requires static shapes (one recording per shape), no CPU syncs (`.item()` errors), and no data-dependent control flow. Outputs get overwritten next run: clone them, or call `torch.compiler.cudagraph_mark_step_begin()`.
   - Candidates: MLM web batches (fixed 128), S2-scratch (fixed 512), screen-det (fixed size), OCR (fixed height).
   - Not the VLMs, STT (variable T) or anything with boolean-mask indexing (`train_s2.py:146-148` `h[mask]`, a hidden sync).
6. **FP8 on Ada.**
   - torchao float8 docs say speedup grows with GEMM size and small shapes can be slower than bf16; layers with dims not divisible by 16 are skipped [V]. Our from-scratch d ≤ 768 models: **don't bother**.
   - The one plausible case is frozen-base LoRA or a full FT of a 2B (d=2048, FFN ~6k) on the laptop.
     - **Speculation [E]:** under a 30 W cap, FP8 GEMMs do about half the work per FLOP, so the power-limited gain could exceed the compute-bound gain.
     - Risk: quality drift. Treat as an experiment (D12), not a default.
   - Transformer Engine would need replacing HF linears with TE modules, which is too invasive for HF/PEFT models. Prefer torchao `convert_to_float8_training`, which swaps `nn.Linear`.
7. **4/8-bit matmul kernels.**
   - bnb NF4 (QLoRA) dequantises to bf16/fp16 per matmul. It is slower than bf16 LoRA; 20–40% is commonly reported [NV]. It buys memory, not speed.
   - Marlin / AWQ / ExLlama kernels are inference-only for us and need sm_80+. Irrelevant on T4; our inference is llama.cpp anyway.
   - torchao int8 weight-only training/QAT exists but is [NV] for our use.
8. **Fused optimizers and the GradScaler sync.**
   - `GradScaler.step` normally calls `.item()` on `found_inf`, one host sync per step. Optimisers with `_step_supports_amp_scaling` (fused Adam/AdamW) receive `found_inf` and `grad_scale` as tensors and skip the sync [NV: from my reading of `torch/amp/grad_scaler.py`; re-check on 2.14].
   - So `fused=True` on every fp16-on-T4 trainer removes one sync per step, in addition to the kernel fusion.
   - Missing at: `s2_scratch_train.py:159`, `grounder_scratch_train.py:448`, `stt_scratch_train.py:299`, `ocr/train.py:165`, `screen/detect.py:344`, `train_actor.py:87`, `grpo_ground.py:208`, `train_s2.py:243`. ER A10 named some of these but not the sync argument.
9. **Unsloth: what it actually changes.**
   - Official claims: "2x faster, 70% less VRAM" [V as a claim]. "Unsloth gradient checkpointing" asynchronously offloads checkpointed activations to system RAM: ~30% less memory for ~1.9% extra time; 56K context on an RTX 4090 vs 14K for HF + FA2 [V, their blog].
   - The hand-written Triton RoPE / RMSNorm / CE kernels and the manual LoRA-MLP backprop are described only by secondary sources [NV].
   - For us: Qwen3.5 hybrid and GUI-Owl model support is [NV]. The offloaded-checkpoint idea can be reimplemented in ~60 lines with `torch.autograd.graph.saved_tensors_hooks` (B.2 #1), so we don't need to adopt the framework.

### B.2 Memory algorithms

Bytes/param figures here extend ER §3.1. The new part is which of these compose, and what they cost on *this* PCIe and CPU.

1. **Activation checkpointing variants.**
   - Already used in all HF trainers. Non-reentrant everywhere except `grpo_ground.py:206` and `:257`, which call `gradient_checkpointing_enable()` with no kwargs. The transformers default is reentrant [NV for 5.27]. Pass `{"use_reentrant": False}`, as `train_actor.py:76` does.
   - **Selective checkpointing** (`torch.utils.checkpoint.create_selective_checkpoint_contexts` with `CheckpointPolicy.MUST_SAVE` for matmul outputs and recompute for cheap pointwise ops) [V API]. It trades a little memory for removing most recompute FLOPs.
     - On a compute-bound GPU that is worth up to ~25% of step time (recompute = 1 of 4 forward-equivalents) [E].
     - It applies to the from-scratch models, which we control (`scratch/model.py`, S2-scratch via HF layers).
   - **Activation offload to CPU**:
     - `torch.autograd.graph.save_on_cpu(pin_memory=True)`; the default is `pin_memory=False`, so set it [V]. It is synchronous.
     - torchtune `OffloadActivations(use_streams=True)` overlaps D2H on a side stream; a NaN race was fixed in PR #1936 [V]. TRL ships a copy as `get_act_offloading_ctx_manager` [V].
     - Combine with checkpointing: offload only the checkpoint boundaries (the Unsloth recipe).
     - Arithmetic for S2 (d=2048, 28 layers [NV layer count], seq 1536, bs 1): boundary activations = 1536 × 2048 × 2 B × 28 ≈ 176 MB [E]. Small, so not worth it for S2 at seq 1.5k.
     - It is worth it for (a) the VLMs at 1.35M px, where image tokens make T ≈ 2–4k plus the ViT's own ~6.9k-patch activations [E], and (b) any 4–8k-context training.
   - **Reversible layers** (Reformer 2001.04451; RevViT 2302.04869, up to 15.5× lower activation memory [V]). They need an architecture change and do not exist in HF/GGUF exports, so they are only an option for from-scratch conv/ViT models (grounder). Not worth it: the grounder is not activation-bound at 26M.
2. **Optimizer-state reduction** [V claims]:
   - 8-bit AdamW (2110.02861; bnb; paged variants use CUDA unified memory and page only when VRAM is full, with no overhead when everything fits).
   - Adafactor (factored second moment).
   - GaLore 2403.03507: up to 65.5% less optimizer memory; 8-bit GaLore cuts total memory by 63.3%. 7B pretraining in 22–22.8 GB with `galore_adamw8bit_per_layer` (layer-wise update, **single GPU, no DDP**).
   - Q-GaLore 2407.08296: 7B from scratch on an RTX 4060 Ti 16 GB.
   - APOLLO 2412.05270: APOLLO-Mini (rank 1) reaches SGD-like memory and beats AdamW in their pretraining runs; Q-APOLLO-Mini + layer-wise update fits 7B pretraining in ~11 GB at bs 1 (measured on A100).
   - Adam-mini 2406.16793: ~50% less memory, +49.6% throughput on Llama2-7B.
   - Fira 2410.01623: full-rank training under a low-rank optimizer budget.
   - LOMO 2306.09782: 65B full FT on 8× RTX 3090, 10.8% of DeepSpeed's memory. AdaLomo 2310.10195: factored second moment, results on par with AdamW.
   - **BAdam 2404.02827** [V]: block-coordinate Adam (update one block for K = 100 steps, then the next). Llama 3-8B full FT on **one RTX 3090 24 GB**; beats LoRA on 4 of 6 tasks and beats LOMO and GaLore.
   - **LISA 2403.17919** [V]: freeze most middle layers and sample γ layers to train; memory ≈ LoRA; beats LoRA by 10–35% on MT-Bench.
   - **Composability is the key constraint.** Layer-wise or fused updates (GaLore per-layer, APOLLO layer-wise, LOMO/AdaLomo) free each layer's gradient during backward, so they **cannot do gradient accumulation** and need the full batch in one micro-batch, and they do not combine with DDP.
   - BAdam and LISA keep normal Adam semantics (accumulation and clipping work), because only the active block has gradients and optimizer state.
   - **For full fine-tunes of 1–3B on 8 GB, BAdam or LISA is the most practical** [E]. They are plain PyTorch (freeze/unfreeze plus re-create the optimizer for the active block), and they keep accumulation, which our small-batch scripts need.
3. **Gradient accumulation vs micro-batching.**
   - Accumulation is what makes offload cheap: transfer and CPU-optimizer costs are paid per *optimizer step*, compute per *token*.
   - `train_actor.py` (accum 8, bs 1) and `actor_text_lite_train.py` (bs 1) are also *launch-overhead-bound* at bs 1 with short rows. Packing (ER A9) beats raising accumulation.
4. **ZeRO / FSDP on 1 GPU or 2×T4.**
   - Single GPU: ZeRO stages do nothing without offload; only ZeRO-Offload/Infinity matter.
   - 2×T4: FSDP2 `fully_shard` with `CPUOffloadPolicy(pin_memory=True)` offloads params, grads and optimizer state and runs the step on CPU [V]. A mesh of 2 is fine.
   - Kaggle RAM (~30 GB) caps CPU-resident fp32 state at ~1.8B params [E: 30 GB × 0.9 / 16 B].
   - ZeRO-Offload 2101.06840: 13B on one V100 32 GB, 40 TFLOPS for 10B. ZeRO-Infinity 2104.07857: GPU + CPU + NVMe [V]. DeepSpeed CPU-Adam uses AVX2 or AVX-512; our CPU has AVX2 only [M]. Throughput on 20 hybrid cores is [NV].
5. **NVMe offload** for this laptop:
   - LoHan/Fuyou 2403.06504 [V]: fine-tuned 175B on an RTX 4090 + 256 GB RAM using SSDs, and 2.32× ZeRO-Infinity throughput on 13B.
   - Our root NVMe is a **DRAM-less P310 behind LUKS**. Sustained mixed read/write under dm-crypt will be well below its rated 7 GB/s sequential read [E]. Use the PM9A1 (not encrypted, but exFAT; it would need reformatting, which is the user's call) or accept ~1–3 GB/s [E].
   - NVMe writes wear the drive: optimizer offload rewrites 12 B/param per step.
6. **Quantised base weights.** QLoRA 2305.14314: 65B on 48 GB [V]. QA-LoRA 2309.14717: group-wise INT4-aware LoRA that merges into INT4 without loss [V], which suits our GGUF Q4 export because it removes the merge-then-requantise mismatch [E]. GGUF k-quants are not INT4 group quant, so the benefit is [NV].
7. **Sequence packing with varlen attention.**
   - HF `DataCollatorWithFlattening`: up to 2× throughput (FLAN) and 1.4× (OrcaMath) [V], but the blog requires `attn_implementation="flash_attention_2"`. With SDPA, packed sequences need a block-diagonal mask (no flash) or cross-contamination [NV for transformers 5.x SDPA position_ids support].
   - On T4 there is no FA2, so use length bucketing (`train_s2.make_batches`), which needs no kernel.
   - On the laptop, FA2 varlen if it builds (D9).
8. **Zeroth-order** (MeZO 2305.17333): inference-level memory; 30B on one A100 80 GB vs 2.7B with backprop [V]. It converges far slower and needs prompts or a strong init, so it is only for tiny-data adapter tuning. Don't bother (§E).

### B.3 Data transfer

1. **PCIe budget.** Gen4 x8 ≈ 15.75 GB/s theoretical, ~12 GB/s pinned [E, to be measured in D1]. Rules for whether offload is "free" on this machine [E]:
   - Optimizer offload (grads down, params up) costs ~4 B/param per *optimizer step*. At 1.5B that is 6 GB ≈ 0.5 s, plus CPU Adam.
     - CPU Adam is memory-bound: ~28–32 B/param touched ≈ 45 GB at 1.5B. At ~50–70 GB/s effective DDR5 that is ~0.7–0.9 s [E].
     - Compute per optimizer step at 32k tokens: 8 × 1.5e9 × 32,768 / 8e12 ≈ 49 s (factor 8 = 6 + 2 recompute).
     - **Overhead ≈ 3% [E].** The slow GPU is why offload is cheap here.
   - Parameter streaming (ZeRO-3 offload or layer streaming) costs bytes(weights) × 3 (forward, recompute, backward) per *micro-batch*. Example: 3B bf16 = 6 GB × 3 = 18 GB ≈ 1.5 s, against 8 × 3e9 × 4096 / 8e12 ≈ 12 s compute at 4k tokens per micro-batch. **~12% if not overlapped, ~0% if prefetched on a side stream [E].**
   - NF4 base streaming for QLoRA (0.55 B/param): 14B ≈ 7.7 GB × 3 ≈ 23 GB ≈ 1.9 s per micro-batch vs 6 × 14e9 × 2048 / 8e12 ≈ 21 s. **~9% [E].**
   - **Conclusion:** on this machine, at today's 30 W cap, PCIe is not the bottleneck for offload designs with ≥2k tokens per micro-batch. RAM capacity (62 GB) and CPU-optimizer speed are. If the power cap rises (A.1 #1), compute speeds up and these ratios roughly double.
2. **Pinned memory + `non_blocking` + streams.**
   - `x.to(dev, non_blocking=True)` from *pageable* memory is effectively synchronous: the driver stages through a pinned bounce buffer. Our cases:
     - `grounder_scratch_train.py:507-513` (7 tensors from `np.empty` buffers);
     - `stt_scratch_train.py:326-327`;
     - `s2_scratch_train.py:170` (`blocks[idx]` is a fresh pageable tensor);
     - `ocr/train.py:179`. The OCR DataLoader has no `pin_memory=True` (`:107`).
   - `pretrain_mlm.py:233` pins per batch on the main thread. That works, but `pin_memory()` allocates and copies each time; the caching host allocator helps.
   - Correct pattern: a DataLoader with `pin_memory=True` (pinning happens in a background thread), then `non_blocking=True`. For custom loops, keep a ring of 2–3 pre-pinned buffers and copy on a side stream with an event.
3. **Transfer less.**
   - The grounder sends **fp32 images: 24 × 3 × 384 × 640 × 4 B = 70.8 MB per step** [E arithmetic].
   - Sending uint8 HWC (17.7 MB) and doing `permute` / `float` / `(x/127.5 - 1)`, brightness jitter and even crop-resize on GPU cuts host CPU work (the numpy float conversion, divide and transpose at `:478-482`) and PCIe bytes by 4×.
   - With nvJPEG (`decode_jpeg(list_of_bytes, device="cuda")`), only compressed JPEG bytes cross PCIe, roughly 10–50× smaller [E]. Note that torchvision decode is deprecated in favour of TorchCodec [V].
4. **GPU-side augmentation.**
   - Grounder crop/resize/brightness: use `F.interpolate` or `torchvision.transforms.v2` on CUDA tensors.
   - STT SpecAugment (`stt_scratch_train.py:316-324`, numpy copy + masks per utterance): do it as batched masks on GPU.
   - STT log-mel: `torch.stft` on GPU instead of numpy (ER A11 covered the RAM side).
5. **DataLoader settings.**
   - `num_workers` 4–8 on the laptop. The wrapper caps `OMP_NUM_THREADS=4`; set `torch.set_num_threads(1)` inside workers.
   - `pin_memory=True`, `persistent_workers=True`, `prefetch_factor` 2–4.
   - Kaggle has 4 vCPU [NV], so 2–3 workers.
   - PIL decode of 1080p JPEGs is ~10–20 ms each [E]. At 24 images per step that is 0.25–0.5 s per step of main-thread CPU, while the GPU waits because of the per-step `float(loss)` sync (B.3 #7).
6. **Memory-mapped pre-tokenised shards.** `pretrain_mlm.py:81-100` already uses `np.memmap(uint16)` with random offsets. That is the reference.
   - Port it to S2-scratch, which today tokenises with a Python loop (`s2_scratch_train.py:141-150`) after streaming from the HF Hub.
   - Send `uint16`/`int32` to the GPU and cast there; that is 4× fewer bytes than int64. Trivial at these sizes, but free.
   - **Avoid HF Hub streaming** (rate limits). Use a Kaggle Dataset holding `.u16` shards, WebDataset tars of JPEG + JSON for images, and fp16 `.npy` mel shards for speech.
7. **Hidden host-device syncs.**
   - Each `float(t)`, `.item()`, `.cpu()`, `.tolist()`, `int(t.sum())`, boolean-mask indexing, `torch.nonzero` and `print(tensor)` blocks the CPU until the GPU queue drains. The next batch can then not be prepared or enqueued in overlap.
   - Cost per sync is small (~10–50 µs) *if* the CPU has nothing else to do. It is large when the main thread also does data prep, which is the case for the grounder, the actor trainers and STT.
   - The exact list is in B.5.
8. **NCCL for 2×T4** (assumed no P2P [NV]):
   - Check with `nvidia-smi topo -p2p p` and `NCCL_DEBUG=INFO` in the first session. If DDP hangs, set `NCCL_P2P_DISABLE=1`; this is the common fix for PCIe-only hangs [V, community reports].
   - Arithmetic [E] for S2-scratch: DDP all-reduce of 135M fp32 grads = 540 MB. A 2-rank ring sends ~270 MB each way through host shared memory, ~0.05–0.1 s per step. DDP bucketing (`bucket_cap_mb`, default 25) overlaps that with backward.
   - `fp16_compress_hook` / `bf16_compress_hook` halve it; PowerSGD (`powerSGD_hook`) is not needed at this size [V hooks exist].
   - **DataParallel** (current) instead broadcasts fp32 params (540 MB), scatters inputs, gathers fp32 logits (32 × 512 × 16,384 × 4 B ≈ 1.07 GB) to GPU0 and reduces grads, every step and all through the host. That is ~2 GB of PCIe traffic per step [E], which is why ER measured ≤1×.

### B.4 "Bigger on the same device" algorithms

| Technique | Evidence [V] | Fit for us | Verdict |
|---|---|---|---|
| Sparse upcycling | 2212.05055: beats dense using ~50% of the dense sunk cost | S2-scratch → 8×top-2 (~660M total / ~210M active, ER §3.4); memory with 8-bit Adam or BAdam fits the laptop | After S2-scratch dense is good (ER #11) |
| MoE training with experts offloaded | No mature *training* tool found. Inference offload is mature (llama.cpp `--n-cpu-moe`). | Expert-streaming QLoRA of a 30B-A3B: 17.5 GB NF4 [ER, Unsloth docs] × 3 passes ≈ 52 GB per micro-batch ≈ 4.4 s vs ~11 s compute (3B active, 4k tokens) [E]. Needs a custom hook that streams each MoE layer's expert weights; with large batches all experts are touched. | Research only. Risky; no off-the-shelf path. |
| Model growth (G_stack, LiGO) | G_stack 2405.15319: 7B reaches the same loss with 194B vs 300B tokens (54.6%); LiGO 2303.00980: up to 50% compute saved | Grow `obuntu-enc` 8 → 16 layers, S2-scratch 16 → 32 | Cheap: copy blocks. Measured at equal FLOPs on a small proxy: no gain over the small model, no loss against big-from-scratch ([s2-scratch-shards.md](s2-scratch-shards.md#growing-the-model-mid-run)). |
| Parameter sharing / looped depth | ER §3.5 | GGUF duplicates the weights | Don't bother for shipped models |
| Distillation from teachers in RAM | ER §3.3 (llama.cpp MoE offload) | Precompute teacher top-k logits offline, so the teacher never sits in training VRAM | Yes (ER #5, #6, #10) |
| Block-wise / layer-wise training | BAdam 2404.02827 (8B on 24 GB), LISA 2403.17919 | **Full FT of a 1.5–3B on 8 GB** [E, §C] | **Best new lever for full FT** |
| Fused-update optimizers | LOMO 2306.09782, AdaLomo 2310.10195 | No accumulation; clipping needs two backward passes (LOMO) | Second choice after BAdam |
| Low-rank optimizer state | GaLore 22 GB/7B, Q-GaLore 16 GB/7B, APOLLO ~11–12 GB/7B (bs 1) | Pretraining from scratch at 0.3–1B fits memory, but compute does not (§C) | Memory yes, compute no |
| Offload (ZeRO-Offload / Infinity / LoHan) | 13B on 1 V100 32 GB; 175B on an RTX 4090 + 256 GB RAM | 3B full FT in 62 GB RAM; 7B only with NVMe | Possible; slow (§C) |

**What the literature reports, scaled honestly to 8 GB** [E unless V]:

- 7B full-parameter *pretraining* needs ≥ ~11–12 GB even in the most aggressive published setting (Q-APOLLO-Mini, bs 1) [V]. That setting needs int8 weights plus layer-wise updates plus bs 1.
- Scaling by memory (~1.6 B/param plus activations), 8 GB with ~6.5 GB usable supports **~3B params** under the same tricks, in theory [E]. Nobody reports ≤8 GB results that I could find [NV].
- At ~8 TFLOP/s, 3B processes ~330 tok/s (8 × 3e9 per token), about 1.2M tokens/h. That is memory-feasible and compute-absurd for pretraining (20 tok/param = 60B tokens ≈ 50,000 h).
- For fine-tuning (10–100M tokens), 1–3B on 8 GB is both feasible and sensible: 1.5B ≈ 670 tok/s ≈ 2.4M tok/h, so 50M tokens ≈ 21 h [E].

### B.5 Code audit: hidden syncs, unpinned transfers, CPU-bound preprocessing

Lines are at `208e40a`. "Sync" means a host-device synchronisation on every (micro-)step.

| # | File:line | Problem | Fix |
|---|---|---|---|
| S1 | `tools/training/screen/detect.py:233` | `loss_fn` returns `(l_hm.item(), l_wh.item(), l_off.item())`: **3 syncs every step**, used only every 100 steps (`:364-366`) | Return detached tensors; call `.item()` only inside `if step % 100 == 0` |
| S2 | `tools/training/scratch/pretrain_mlm.py:242` | `n_tok += int(att.sum())` on the **GPU** tensor: 1 sync per micro-step (×accum) | Compute `int(att.sum())` on the CPU tensor *before* `.to(device)` (line 234), or accumulate a GPU tensor and read it every 500 steps |
| S3 | `tools/training/scratch/pretrain_mlm.py:233` | `pin_memory()` per batch on the main thread; batch build (`Batches.next`) is synchronous numpy | Background thread or `DataLoader(IterableDataset)` producing pinned batches; prefetch 2 |
| S4 | `tools/training/train_s2.py:303` | `run_tok += int(att.sum())` on GPU: sync per micro-step | Count on the CPU in `collate` (lengths are known: `sum(len(rows[i]["input_ids"]) for i in ids)`) |
| S5 | `tools/training/train_s2.py:305` | `float(loss.detach())` per micro-step | `run_loss_t += loss.detach() * n` (GPU tensor); read every 10 steps |
| S6 | `tools/training/train_s2.py:148` | `n = int(mask.sum())` plus boolean indexing `h[:, :-1][mask]` (`:146`): inherent syncs | Acceptable (needed for chunking). Alternative: compute `n` on the CPU from labels in `collate` and use `torch.where`/`index_select` with CPU-built indices sent with the batch |
| S7 | `tools/training/train_s2.py:117` | `x.to(device)` etc. from pageable tensors, built row by row in Python (`:114-116`) | Build in numpy, `pin_memory()`, `non_blocking=True`; or move `collate` into a DataLoader worker |
| S8 | `tools/training/train_s2.py:318` | `gpu_util()` spawns `nvidia-smi` every 10 steps (~50–100 ms each [E]) | Use `torch.cuda.utilization()` (pynvml) or log every 50 steps |
| S9 | `tools/training/actor/train_actor.py:132,134` | `loss.item()` twice per micro-step; combined with `encode()` (PIL open + LANCZOS resize + **two** processor calls, `:103-113`) on the main thread, CPU prep and GPU compute fully serialise | One `l = loss.detach()`, accumulate on GPU, `.item()` at log; move `encode` into a DataLoader worker (ER A5/A6) so the next sample is prepared during the current step |
| S10 | `tools/training/actor/train_actor.py:113` | `proc(...).to(0)`: pageable, synchronous | Return CPU tensors from the worker with `pin_memory=True`; `.to(0, non_blocking=True)` |
| S11 | `tools/training/actor/grpo_ground.py:311` | `torch.cuda.empty_cache()` **every step**: frees the caching allocator, so the next step re-`cudaMalloc`s everything (slow and fragmenting) | Remove, or do it only after generation when switching phases if OOM is observed; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` instead |
| S12 | `tools/training/actor/grpo_ground.py:206,257` | `gradient_checkpointing_enable()` with no kwargs: reentrant default [NV for transformers 5.27] | `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` |
| S13 | `tools/training/actor/grpo_ground.py:280` | `.tolist()` per completion (needed to find EOS) | Do one `seqs` tensor `.cpu()` per group, not one per completion |
| S14 | `tools/training/actor/grpo_ground.py:223-233` | Image decode + thumbnail + processor on the main thread before generation; GPU idle meanwhile | Prefetch the next prompt's `inp` in a thread while rollouts run (generation releases the GIL inside CUDA calls) |
| S15 | `tools/kaggle/grounder_scratch_train.py:458-514` | `collate_batch` decodes 24 JPEGs with PIL, crops and resizes, converts to **fp32** and normalises in numpy on the main thread, then `non_blocking` from **pageable** arrays (`:507-513`) | `Dataset` + `DataLoader(num_workers=3, pin_memory=True, persistent_workers=True)` returning **uint8** CHW; normalise and brightness-jitter on GPU; optionally nvJPEG decode on GPU |
| S16 | `tools/kaggle/grounder_scratch_train.py:576` | `float(loss.detach())` every step | Accumulate on GPU; read at epoch end |
| S17 | `tools/kaggle/grounder_scratch_train.py:448` | AdamW without `fused=True` under GradScaler: extra `found_inf.item()` sync plus foreach kernels | `fused=True` (B.1 #8) |
| S18 | `tools/kaggle/s2_scratch_train.py:169-170` | `blocks[idx]` creates a pageable tensor, so `non_blocking` is synchronous | `blocks = blocks.pin_memory()` once; `torch.index_select(blocks, 0, idx, out=pinned_buf)`, then copy. Or move all of `blocks` to the GPU: 30M tokens × int64 = 240 MB, or 60 MB as int16→int32 |
| S19 | `tools/kaggle/s2_scratch_train.py:185` | `float(loss.detach())` per step; prints every 250 | GPU accumulator |
| S20 | `tools/kaggle/s2_scratch_train.py:139` | `nn.DataParallel`: ~2 GB PCIe traffic per step via host [E, B.3 #8] | DDP (ER A2) |
| S21 | `tools/kaggle/s2_scratch_train.py:143-150` | Per-document `hf_tok.encode` Python loop for 30M tokens | `encode_batch` or offline `.u16` shards (ER A8) |
| S22 | `tools/kaggle/stt_scratch_train.py:215` | Still `torch.cuda.is_bf16_supported()` **on this branch**; the fp16 fix is on `fix/stt-scratch-efficiency`, not merged here | Merge that branch first |
| S23 | `tools/kaggle/stt_scratch_train.py:313-330` | SpecAugment numpy copy per utterance on the main thread; pageable `non_blocking`; `torch.tensor(targets, device=...)` from a Python list | GPU SpecAugment on the padded batch; pinned buffers; build targets as a numpy int32 array |
| S24 | `tools/kaggle/stt_scratch_train.py:394` | `float(loss.detach())` per step | GPU accumulator |
| S25 | `tools/kaggle/actor_text_lite_train.py:132-133,141` | `torch.tensor([ids], device=device)` from Python lists (synchronous H2D) plus `float(out.loss.detach())` per micro-step at bs 1 | Pre-tensorise rows once on the CPU (pinned); pack (ER A9); GPU accumulator |
| S26 | `tools/kaggle/actor_vision_lite_train.py:221-233` | Two processor calls with the image per row (ER A5), on the main thread; pageable `.to(device)` | DataLoader worker; one processor call |
| S27 | `tools/training/ocr/train.py:107,179` | DataLoader without `pin_memory=True`, so `non_blocking` at `:179` is synchronous; fp32 with no autocast or TF32 | `pin_memory=True`; bf16 autocast on the laptop (ER A10) |
| S28 | `tools/training/scratch/model.py:131-133` | Float additive mask always passed to SDPA, which rules out the flash backend even with no padding | Pass `attn_mask=None` when the batch has no padding (web batches); measure (D11) |
| S29 | All fp16 trainers | `GradScaler.step` + non-fused AdamW = `found_inf.item()` sync per step | `fused=True` (B.1 #8) |
| S30 | `tools/training/scratch/gpu_wait.sh` | `OMP_NUM_THREADS=4`, ≤6 threads, `nice 19`: fine for GPU-only jobs, but would starve CPU-Adam offload or 4+ DataLoader workers | Per-job override (`OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}`) for offload jobs |

Already right, keep as reference:

- `screen/detect.py:341-343`: DataLoader with workers, pin_memory, persistent workers.
- `pretrain_mlm.py:261`: loss read only every 50 steps.
- `pretrain_mlm.py:189-190`: fused AdamW.
- `train_actor.py:126-127` and `grpo_ground.py:293-295`: `logits_to_keep`.
- `train_s2.py:140-155`: chunked, checkpointed CE.

---

## C. Max model size on this machine

Assumptions [E]:

- Laptop: inference engines stopped, ~6.5 GB usable VRAM, 62 GB RAM with ~50 GB usable for training state, ~8 TFLOP/s effective at the current 30 W cap.
- T4: ~14.5 GB usable per GPU, ~27 GB usable RAM, ~15–20 TFLOP/s effective fp16 per GPU [NV].
- Activations: seq 1–2k with checkpointing, ~0.5–1.5 GB.
- "Max" = fits memory. "Sensible" = finishes a useful token budget in ≤ ~100 laptop-hours or ≤ ~4 Kaggle sessions.
- Throughput penalty is versus a plain bf16/AdamW run of the same model if it fitted. All figures are estimates.

### C.1 Laptop: RTX 2000 Ada 8 GB + 62 GB RAM + NVMe

| Regime | Technique stack | GPU B/param | Max params (memory) | Sensible | Penalty [E] | Tokens/s at max [E] |
|---|---|---|---|---|---|---|
| **(a) Pretrain, plain** | bf16 autocast, fp32 master, AdamW fused, SDPA flash, selective checkpointing, compile | ~16 | **~0.3B** | **≤ ~150M** (20 tok/param in ~100 h) | 0 (baseline) | 300M: ~2,800 |
| (a) Pretrain, low-memory optimizer | + bnb 8-bit AdamW + fp32 master | ~10 | ~0.5B | same compute limit | ~0–5% | — |
| (a) Pretrain, aggressive | bf16 weights (no master) + stochastic-rounding AdamW8bit [NV: torchao `bf16_stochastic_round`], or APOLLO-Mini / GaLore layer-wise (no accumulation, single GPU) | ~2.5–6 | **~1–2B** | Compute-absurd: 1B × 20 tok = 20B tokens at ~1,000 tok/s ≈ 5,500 h | 0–10% | 1B: ~1,000 |
| (a) Pretrain via growth/upcycling | G_stack (grow trained 150M → 300M), sparse upcycle to ~0.7B total / 0.2B active | ~10 (8-bit) | ~0.7B total | **The way to get "bigger"** | Continue-train cost only | ≈ active-param speed |
| **(b) Full FT, plain** | bf16 + AdamW8bit + checkpointing + packing | ~10 | **~0.5B** (Qwen3-0.6B tight) | yes | ~0–5% | 0.6B: ~1,700 |
| (b) Full FT, block-wise | **BAdam** (1 block of D active, K = 50–100 steps) or **LISA** (γ = 2 layers), bf16 weights, fp32 Adam only for the active block, checkpointing, CE-on-labels | ~2.2–2.5 + active block × 16 | **~2B** (Qwen3.5-2B / GUI-Owl-2B LM full FT) | yes for ≤50M-token SFT | Compute: the backward still runs through the whole network (dX), so no saving; convergence per step lower than full Adam on some tasks (papers report parity or better) | 2B: ~500 |
| (b) Full FT, block-wise + layer streaming | `offload_ft.py`: as above, with every frozen layer streamed from pinned RAM (`stream_offload.py`); blocks are layers or row stripes across all layers | 2 stream slots + active block × 16 (× 10 with 8-bit AdamW) + head | **8B** [M] (3.69 GiB peak allocated with 4.5 GB free); host RAM 2–4 B/param | yes where nothing else fits | Backward stops at the active layer (layer blocks); slower per step than plain full FT [M] | 4B: 409–701 [M]; 8B: 221–336 [M, 30 W] |
| (b) Full FT, CPU optimizer offload | FSDP2 `CPUOffloadPolicy` or DeepSpeed ZeRO-2 Offload (fp32 master + Adam on CPU, AVX2), bf16 weights on GPU, grads streamed out | ~2 + buckets | **~2.5B** (GPU weight-bound); CPU needs 16 B/param → 40 GB | yes, with accumulation ≥32k tokens per optimizer step | ~3–10% (B.3 #1) | 2.5B: ~400 |
| (b) Full FT, param + optimizer offload | ZeRO-3 Offload (params streamed, prefetch on), pinned RAM | ~0.5 + activations | **~3B** (RAM-bound: 3B × 16 B = 48 GB) | marginal | ~10–25% | 3B: ~280 |
| (b) Full FT, NVMe | ZeRO-Infinity or LoHan-style, optimizer states on NVMe (PM9A1 preferred) | ~0.5 | **~7B** (RAM holds bf16 params 14 GB; NVMe 84 GB of states) | **No:** ~100–140 tok/s; plus NVMe rewrite wear of ~84 GB per step | 25–60% (NVMe ~1–3 GB/s under LUKS) | 7B: ~100 |
| **(c) LoRA bf16** | bf16 base + LoRA r16–64, checkpointing, chunked CE, packing | ~2 | **~2.5B** (measured: S2 2B at 4.9–5.0 GB peak, 850 tok/s) | yes | 0 | 2B: 850 [M] |
| (c) QLoRA | NF4 + double quant, bf16 compute, paged 8-bit Adam on LoRA, offloaded checkpoint boundaries | ~0.55–0.6 + unquantised embeddings/head | **~7–8B text** at seq ≤ 2k; **4B VLM** (done) | yes | ~20–40% vs bf16 LoRA (dequant) [NV] | 8B: ~200 |
| (c) QLoRA + base streaming | NF4 base layers in pinned RAM, streamed per layer with side-stream prefetch (`stream_offload.py`, D14; Accelerate's offload is synchronous) | ~0.1 + 2 layers + activations | **~14B dense** (RAM-cheap: 7.7 GB) | yes up to 8B [M] | 3–5% over QLoRA [M, 0.6–4B at the 30 W cap] | 8B: 228 [M, 30 W]; 14B: ~100 |
| (c) MoE QLoRA + expert streaming | as above, per MoE layer | — | 30B-A3B (17.5 GB NF4) | research, risky | ~40% [E] | ~300 (3B active) |

### C.2 Kaggle 2×T4 (fp16 + GradScaler only; no FA2, no bf16; ~30 GB RAM)

| Regime | Technique stack | Max params | Sensible | Penalty [E] |
|---|---|---|---|---|
| (a) Pretrain | DDP ×2, fp16 + GradScaler, fused AdamW, SDPA mem-efficient (expand GQA K/V), bucketed DDP + `fp16_compress_hook` | ~0.7B per GPU (16 B/param) | **≤ ~150–250M** per 2–4 sessions (ER §3.2) | DDP comm ~5–10% unhidden without P2P |
| (a) Pretrain, low-memory | + 8-bit AdamW | ~1.2B | compute-bound as above | ~0–5% |
| (b) Full FT | FSDP2 across 2 T4 + AdamW (16 B/param / 2) | ~1.4B | yes | ~10–20% (all-gathers via host) |
| (b) Full FT + CPU offload | FSDP2 `CPUOffloadPolicy(pin_memory=True)` | ~1.6–1.8B (RAM-bound at 30 GB) | yes | 15–40% (Kaggle CPU is weak [NV]) |
| (b) Full FT, block-wise | BAdam/LISA per GPU (DDP with only the active block having grads) | ~5B per GPU memory-wise | compute-bound at ~200–300 tok/s per GPU | ~0 |
| (c) QLoRA, DDP | NF4 per GPU, fp16 compute | ~14B text at short seq | yes, but fp16 overflow risk for some bases [NV per model] | ~20–40% vs fp16 LoRA |
| (c) QLoRA, split model | NF4 split over 2 GPUs (pipeline, sequential) | ~30B dense (17 GB NF4) | slow (one GPU idle at a time) | ~50% |

**Bottom line:**

- Full fine-tunes of **~2B fit on the 8 GB laptop** with BAdam/LISA or CPU-offloaded Adam, up from ~0.5B today.
- QLoRA reaches **~8B**, or ~14B with custom base streaming.
- Pretraining stays compute-limited at ~150M dense. Size beyond that has to come from growth, upcycling or distillation, not from memory tricks.
- The single cheapest throughput lever is the **30 W power cap**.

---

## D. Ranked implementation tasks (each one PR)

**Benchmark protocol (shared by all tasks):** laptop, inference engines stopped, `powerprofilesctl` state recorded, 200 steps, the first 20 discarded as warmup.

- Log `tok_s` (or samples/s), median step time from `torch.cuda.Event` timing, `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`, and GPU power and clock (from `nvidia-smi --query-gpu=power.draw,clocks.sm` once per 20 steps, outside the timed region).
- Loss at step 200 must match the baseline within seed noise (run 2 seeds).
- Put a shared harness in `tools/training/bench/step_bench.py` (new) that wraps a `step_fn` and writes JSON.

| Rank | Task | Script(s) | Change | Micro-benchmark (200 steps) | Expected [E] |
|---|---|---|---|---|---|
| **D0** | **Power-cap check (no code)** | — (user action) | Record `nvidia-smi -q -d POWER,PERFORMANCE` under `balanced` vs `performance` while running the D1 harness | `tok_s` of the MLM (`pretrain_mlm.py`, 200 steps) at each profile | If the cap rises 30 → 60 W: up to ~1.3–1.7× on matmul-bound jobs (power-limited clocks); 0 if the cap is firmware-fixed |
| **D1** | Host-device bandwidth and sync probe | new `tools/training/bench/pcie_probe.py` | Measure pinned vs pageable H2D/D2H (16 MB–1 GB), side-stream overlap and `.item()` latency | GB/s table; establishes the real PCIe number used in §C | Replaces the [E] 12 GB/s figure |
| **D2** | Remove per-step syncs (S1, S2, S4, S5, S9, S16, S19, S24, S25) plus one shared `RunningMean` GPU accumulator | `screen/detect.py`, `scratch/pretrain_mlm.py`, `train_s2.py`, `actor/train_actor.py`, `kaggle/grounder_scratch_train.py`, `kaggle/s2_scratch_train.py`, `kaggle/stt_scratch_train.py`, `kaggle/actor_text_lite_train.py` | Accumulate detached GPU tensors; `.item()` only at log steps; count tokens on the CPU | Step time on detect.py and pretrain_mlm.py (small models show it most); `torch.profiler` count of `cudaStreamSynchronize` / `aten::item` per step must drop to ≤1 | 2–10% on small models, ~0 on 2B (directional) |
| **D3** | `fused=True` AdamW everywhere, plus a GradScaler-sync check | the 8 sites in B.1 #8 | `torch.optim.AdamW(..., fused=True)` when on CUDA | Optimizer-step time (CUDA events around `scaler.step`); profiler shows no `found_inf` `.item()` under fp16 (`--force-fp16` flag on the laptop) | Small step-time gain; 1 fewer sync per step |
| **D4** | Grounder input pipeline: DataLoader workers, pinned uint8, GPU normalise/augment | `kaggle/grounder_scratch_train.py:458-514` | `GroundDS(Dataset)` doing PIL decode + crop → uint8 HWC; `DataLoader(num_workers=3, pin_memory=True, persistent_workers=True, prefetch_factor=4)`; on GPU: `.permute().float().div(127.5).sub(1)`, brightness jitter | Samples/s and GPU util over 200 steps on a local 2k-pair subset (laptop); peak host RSS; byte-exact check of the non-augmented path vs old `collate_batch` | 2–4× samples/s if PIL-bound (likely) |
| **D5** | T4 attention sanity: no math fallback, expanded GQA | `kaggle/s2_scratch_train.py`, `kaggle/actor_text_lite_train.py` | Startup self-test: one forward under `sdpa_kernel([EFFICIENT_ATTENTION])`. If it raises, expand K/V with `repeat_kv` before SDPA (`enable_gqa=False`) rather than falling back to eager attention | On the laptop, emulate it by forcing `sdpa_kernel(EFFICIENT_ATTENTION)` (runs on sm_89 too): peak memory and step time at seq 512/2048 vs math | Avoids O(T²) memory on T4; large at seq 2048 |
| **D6** | S2-scratch: DDP + pinned/GPU-resident blocks + `.u16` memmap shards | `kaggle/s2_scratch_train.py` | `torchrun --nproc_per_node 2`; DDP with `bucket_cap_mb=50` and `fp16_compress_hook`; all of `blocks` on GPU (≤240 MB) or a pinned ring; data from a Kaggle dataset of `.u16` (reuse `scratch/prepare_corpus.py`) | Laptop (1 GPU, DDP world 1, fixes data path only): `tok_s` and step time vs current. Kaggle: tok/s per GPU with DP vs DDP, first 200 steps | DDP ~1.6–1.9× over DP on 2×T4 (ER A2); data path: setup time minutes → seconds |
| **D7** | Selective activation checkpointing + compile for `obuntu-enc` / S2-scratch | `scratch/model.py`, `scratch/pretrain_mlm.py` (`--sac` flag) | `checkpoint(block, use_reentrant=False, context_fn=partial(create_selective_checkpoint_contexts, policy))`, saving matmul outputs, recomputing norm/act; `--compile` on with bucketed shapes | Peak memory and tok/s for d384 × 8L and a 12L/d512 config at bs that fills 6 GB | Lets the bigger teacher encoder (ER 1.1 #2) fit with bigger batches; tok/s +5–15% vs full checkpointing |
| **D8** | **Block-wise full fine-tune (BAdam/LISA mode)** | `kaggle/actor_text_lite_train.py` (laptop-runnable), then `train_s2.py` | `--full-ft badam --block-steps 50`: freeze all; each block = 1 decoder layer (+ embed/head blocks); a new fp32 AdamW for the active block's params (fp32 master copy for that block only); bf16 for the rest | Qwen3-0.6B and Qwen3.5-2B on the laptop: peak memory (must be ≤6.5 GB at 2B), tok/s, loss after 200 steps vs LoRA r32 at the same lr schedule | **Makes 2B full FT fit on 8 GB** (~0.5B today). **Done [M]** as `offload_ft.py` on top of D14's streamer ([offload-full-ft.md](offload-full-ft.md); 30 W cap, 4.5 GB free with `llama-server` resident): Qwen3-4B full FT at 3.15 GiB peak allocated (409–701 tok/s) and Qwen3-8B at 3.69 GiB (221–336 tok/s, 8-bit AdamW on the active block), while plain full FT stops at 0.36B (3.58 GiB) in the same free VRAM. Per step it converges slower than plain full FT and is at best level with (Q)LoRA r32; the learning rate needs tuning per model. |
| **D9** | FA2 (or HF `kernels`) for the VLM trainers on the laptop | `actor/train_actor.py`, `actor/grpo_ground.py` | `--attn {sdpa,flash_attention_2}`; try `kernels-community/flash-attn` before building from source | Per-sample step time and peak memory at max_pixels 1.35M, sdpa vs FA2; dev loss equal | 10–30% on vision-token-heavy steps (directional, [NV]) |
| **D10** | Activation offload of checkpoint boundaries for VLM training | `actor/train_actor.py` (`--offload-acts`) | Wrap the forward in a TRL/torchtune `OffloadActivations(use_streams=True)` context | Peak memory vs step time at max_pixels 1.35M and 2.0M; record the largest max_pixels that fits | ~0.5–1.5 GB freed for a ≤5% step-time cost (Unsloth reports 1.9%), so GRPO can run at the inference resolution (ER §6.1 note) |
| **D11** | SDPA mask hygiene in `scratch/model.py` | `scratch/model.py:131`, `pretrain_mlm.py` web batches | Pass `attn_mask=None` (flash-eligible) when there is no padding; otherwise a bool mask | MLM tok/s, web-only batches, 200 steps | 0–10% at seq 128 (small; cheap) |
| **D12** | Optional FP8 (torchao float8) experiment for 2B LoRA on Ada | `train_s2.py` (`--fp8` flag, sm_89 only) | `convert_to_float8_training(model.base_model, module_filter_fn=dims % 16 == 0 and not lm_head)` before PEFT wrap [NV compatibility with PEFT LoRA layers] | `tok_s`, peak memory, power draw, and dev loss at 200 steps vs bf16; abort if the loss gap exceeds seed noise | Unknown; possibly a gain under the power cap (speculative) |
| D13 | GRPO hygiene | `actor/grpo_ground.py:206,257,280,311` | Remove the per-step `empty_cache`; non-reentrant checkpointing; one `.cpu()` per group; prefetch the next prompt in a thread | Wall time per GRPO step (20 steps is enough) and peak memory with `expandable_segments:True` | 5–15% per step (directional) |
| D14 | QLoRA base streaming prototype (research) | new `tools/training/stream_offload.py`, used by `train_vlm_grounding.py` or `train_s2.py` | Forward pre-hooks move each decoder layer's NF4 weights from pinned RAM on a side stream one layer ahead; post-hooks free them; recompute re-fetches | 8B text model: peak memory (target <4 GB) and tok/s vs plain QLoRA (which fits at 8B) | Proves the 14B path; ~10–20% slower than QLoRA if overlap works. **Done [M]** (`stream_offload.py`, `train_s2.py --qlora --stream-layers`, `bench_stream_offload.py`; 30 W cap, seq 1024): Qwen3-8B QLoRA trains at 2.79 GB peak allocated, 228 tok/s, while plain QLoRA needs a 5.55 GiB weight block and does not load in the 4.3 GiB left next to llama-server; overhead vs resident QLoRA +3–5% (0.6B–4B), +12% without prefetch; streamed gradients are bit-identical under deterministic kernels |

Order of work: D0–D3 are hours of work each and de-risk all measurements. D4–D6 fix the Kaggle data and DDP path. D8 is the headline "bigger model on the same GPU" PR. D9, D10 and D13 help the actor. D12 and D14 are experiments.

---

## E. Risks and don't-bother

| Item | Why |
|---|---|
| Liger / Cut-CE / Unsloth / any Triton matmul kernel **on T4** | Triton ≥ 3.3 uses FMA, not tensor cores, below sm_80 [V]. Liger has open fp16/GradScaler gradient bugs (#1697 and others) [V]. Use plain PyTorch + cuBLAS on T4. |
| `torch.compile` on P100 | Triton does not support Pascal [V]. Gate on cc ≥ 7.0. |
| `max-autotune` on T4 | Triton matmul templates are FMA-only there. |
| FA3 | Hopper only [V]. |
| FA2 on T4 | Not supported. The `ssiu/flash-attention-turing` fork has a different API; use only if D5 shows mem-efficient SDPA is the bottleneck. |
| FP8 for from-scratch models (d ≤ 768) | Small GEMMs can be slower than bf16 [V torchao docs]. |
| DeepSpeed on Kaggle | Install friction, plus 30 GB RAM caps offload at ~1.8B anyway. FSDP2 is in-tree. |
| NVMe optimizer offload on the laptop | ~100 tok/s at 7B [E], wear on a DRAM-less QLC-class drive behind LUKS, and the root FS shared with the OS. Only for a one-off, if ever. |
| Layer-wise-update optimizers (GaLore per-layer, APOLLO layer-wise, LOMO) with our accumulation-heavy loops | Incompatible with gradient accumulation and DDP [V GaLore README]. Prefer BAdam/LISA, which keep Adam semantics. |
| Dense pretraining > ~300M on either platform | Compute, not memory, is binding (§C). Use growth, upcycling or distillation. |
| Expert-offloaded MoE training | No mature tool; the custom hooks are high-risk. Keep MoEs as inference teachers (ER §3.3). |
| MeZO / zeroth-order | Memory = inference, but convergence is far slower [V claim on memory]. Not worth it when BAdam/QLoRA fit. |
| Reversible layers | Architecture change, no GGUF/ONNX benefit, and our small models are not activation-bound. |
| Gradient compression (PowerSGD) on 2×T4 | Comm is ≤10% at our sizes with DDP bucketing [E]. `fp16_compress_hook` is enough. |
| Trusting `non_blocking=True` on pageable memory | It is synchronous. Pin first (B.3 #2). |
| Training while `llama-server` is resident | Leaves ~4 GB [M]; all §C numbers halve. Stop inference engines, or schedule via `gpu_wait.sh` with a larger `NEED_MB`. |
| Power-profile change (D0) | It is the user's system setting, and thermals were already at 71 °C with heavy SW thermal-slowdown counters [M]. Higher power may just move the limit to thermal throttling. Measure; don't assume. |

### Unverified items to check before relying on them

- transformers 5.27 SDPA `enable_gqa` behaviour on T4;
- the GradScaler fused-optimizer no-sync path on torch 2.14;
- torchao `bf16_stochastic_round` and float8 + PEFT compatibility;
- Liger support for Qwen3.5 / GUI-Owl;
- the HF `kernels` FA2 availability for torch 2.14 / cu130;
- Kaggle T4 P2P status;
- DDR5 speed;
- whether `powerprofilesctl performance` raises the GPU cap;
- NF4 dequant overhead percentages.

### Citations (arXiv IDs, verified this session unless marked)

FA2 2307.08691 · FA3 2407.08608 · Liger 2410.10989 · Cut-CE 2411.09009 · Marlin 2408.11743 · 8-bit optimizers 2110.02861 · GaLore 2403.03507 · Q-GaLore 2407.08296 · APOLLO 2412.05270 · Adam-mini 2406.16793 · LOMO 2306.09782 · AdaLomo 2310.10195 · Fira 2410.01623 · BAdam 2404.02827 · LISA 2403.17919 · ZeRO-Offload 2101.06840 · ZeRO-Infinity 2104.07857 · LoHan/Fuyou 2403.06504 · QLoRA 2305.14314 · QA-LoRA 2309.14717 · Reformer 2001.04451 · RevViT 2302.04869 · MeZO 2305.17333 · Sparse Upcycling 2212.05055 · G_stack 2405.15319 · LiGO 2303.00980.

Docs and repos:

- PyTorch: SDPA, `sdp_utils.cpp`, `torch.utils.checkpoint` (SAC), `save_on_cpu`, cudagraph trees, FSDP2 `fully_shard`/`CPUOffloadPolicy`, AdamW `fused`/`foreach`, DDP comm hooks;
- torchao float8; Transformer Engine release notes;
- bitsandbytes installation;
- Triton README and PR #5066;
- `ssiu/flash-attention-turing`;
- xformers `ops/fmha.py`;
- torchtune `_activation_offloading.py` (PR #1936);
- HF blog "packing-with-FA2";
- Unsloth docs and long-context blog;
- torchvision `decode_jpeg`; DALI;
- NVIDIA RTX 2000 Ada laptop line card; T4 and P100 datasheets.
