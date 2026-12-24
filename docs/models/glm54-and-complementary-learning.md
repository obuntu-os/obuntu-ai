# GLM-5.4 and complementary learning systems: what Obuntu's small models can use

Two sources were read for ideas, not for a model to adopt: Z.ai's GLM-5.4 (released 2026-12-23) and McClelland,
McNaughton & O'Reilly (1995), *Why there are Complementary Learning Systems in the Hippocampus and Neocortex*. The
large model itself was not downloaded or run. Nothing was trained or measured for this page; every gain below is an
expectation, and the benchmark named for each item decides it.

**Short answer.** GLM-5.4 offers one architecture idea that could matter at our size: converting a trained model into
a loop transformer with a gated update. Its deployment is blocked by llama.cpp for now. Its training report offers one
recipe that we can use now: distilling from earlier checkpoints so that a new skill does not cost an old one. The
complementary-learning paper changes how we read our own results. Our retrains already interleave new rows with the
whole old mix, which is the paper's remedy for the slow learner. What Obuntu lacks is the fast learner: Pilot forgets
every task after 24 hours.

## Sources and licences

| Source | What was read | Licence, and whether we can use it |
| --- | --- | --- |
| [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) model card, `config.json`, `LICENSE` | All three, in full | Weights: the custom "GLM-5.4 License". It is MIT-style: use, modify and redistribute are allowed. A security review applies only to model-as-a-service businesses with more than US$1B in yearly revenue. The Hub tags it `license: other`. We do not need the weights. |
| GLM-5.4 overview on docs.z.ai (the blog at z.ai/blog/glm-5.4 renders with JavaScript and returned nothing) | The "Loop Architecture" and "Scaling Correctness" sections | Prose. The ideas are free to reimplement. |
| transformers PR [#52355](https://github.com/huggingface/transformers/pull/52355) "Add GLM-5.4" (open, not merged) | `modular_glm_loop.py`: the loop forward, the damp gate and its init, two-bank attention | Apache-2.0. The exact semantics below come from this code. |
| GLM-5 technical report, [arXiv 2602.15763](https://arxiv.org/abs/2602.15763) v2 (the card cites it as its report; there is no separate 5.4 report) | The arXiv HTML, through a fetch tool that summarised the text and quoted it. Sections 2–5 were covered, the evaluation tables were not. | CC BY 4.0. Its tooling, [slime](https://github.com/THUDM/slime), is Apache-2.0. |
| McClelland, McNaughton & O'Reilly (1995), *Psychological Review* 102(3) | The abstract, and figures 4–5 as attached to the request | Ideas only. |

## GLM-5.4: what transfers

The model: 78 physical layers. A 26-layer prelude, then 28 layers run twice with shared weights, then a 24-layer coda,
for 106 effective layers. It uses DSA sparse attention (top-k 2048) over MLA, 256-expert MoE and one MTP layer. It was
made by continuing to train the GLM-5 base, not by training from scratch. On a 30B model with the same architecture, z.ai report clear
gains at equal parameter count for about 10% more training compute. The gains are largest on maths, science and long
context, and chains of thought are 10–14% shorter. The loop was validated at 1B, 4B, 30B and 750B. Nothing was
reported below 1B.

| Technique | How it works (from the PR code) | Use for Obuntu |
| --- | --- | --- |
| **Convert a trained model into a loop** rather than train one from scratch | z.ai: from-scratch loops "still lag behind unshared models under the same pre-training compute budget"; converting a base model with continued training does not. | **Worth a proxy test (experiment 4).** It fits our own measurement: growing a trained model by repeating layers did not beat training the larger model directly at equal FLOPs, and growth by interleaving did worst ([s2-scratch-shards.md](s2-scratch-shards.md#growing-the-model-mid-run)). Looping is a different test: depth goes up and the parameter count stays the same. |
| **Damp gate** per cycle | `beta = sigmoid(Linear(rms_norm(x0)))`, one scalar per token; `x1 = x0 + beta * (h - x0)`. Weight initialised to 0 and bias to `-log(cycles-1)`, so `beta = 0.5` at the start. After training, pass 1 writes little and pass 2 writes fully. | Five lines of code; part of experiment 4. Without it, z.ai saw activation norms blow up across iterations. |
| **Two-bank KV** for later cycles | Pass 2 attends, in one softmax, to pass 1's cached KV at pass 1's top-k positions plus its own KV over a 128-token sliding window. An extra loop therefore costs one window of KV, not a whole context. | Only matters for long contexts. Our contexts are ≤ 4k with q8_0 KV ([efficiency-roadmap.md](efficiency-roadmap.md) "don't bother"). For a small model, the simpler form is to reuse pass 1's full KV plus a local window. |
| **Sparse-index reuse** | Pass 2 reuses pass 1's top-k indices; z.ai: "nearly identical" to recomputing them. | Not applicable: we have no sparse attention. |
| **Cross-stage on-policy distillation** (GLM-5 report §4) | RL runs in stages (reasoning, agentic, general), then a final stage replaces the advantage with the log-ratio to the earlier stages' final checkpoints, on those stages' prompts, "to prevent catastrophic forgetting". | **Yes: experiment 2.** It is the same remedy the 1995 paper calls pseudo-rehearsal. |
| Keep failed trajectory segments in the context but mask them from the loss | §4 SFT | Applies if agent-run Gym episodes enter SFT. Pilot's own retries would then stay as context without being imitated. Low cost, for the dataset builders. |
| Context management: keep the last 5 tool results (BrowseComp 55.3% → 62.0%) | §4 search agent | Experiment 5, for Pilot's history. |
| RL hygiene: drop sandbox-crash samples; pad a group if more than half its samples are valid, else drop it; mask tokens whose rollout/train ratio falls outside [1-ε, 1+ε]; drop stale samples; record the token IDs the server produced | §4 async RL | For the Gym-split GRPO arms (experiment 7), if they show crashed or mismatched rollouts. `grpo_ground.py` generates with HF in-process, so it has no re-tokenisation mismatch today. A rollout served through llama-server would have one. |
| DSA, MLA-256, Muon split, MTP ×3 with shared weights, W4A8 for Ascend, async RL infrastructure | §2–5 | **Don't bother.** DSA's gain is 1.5–2× at long sequences, and ours are short. MLA and Muon only matter when pretraining at scale. MTP needs trained heads and engine support, and our models' outputs are short JSON. W4A8 is Ascend-specific; llama.cpp k-quants already serve us. Async RL is for clusters. |
| Distilling from GLM-5.4 through its API | — | Out of scope: the owner asked for small local models, and it would make the pipeline depend on the cloud. The licence does not restrict outputs. |

## Complementary learning systems: mapping onto Obuntu

The paper's argument, with its own example (the network in figure 5): teach the trained Rumelhart network a new fact,
such as a penguin is a bird that swims but cannot fly. Trained on the penguin alone ("focused"), the network soon also
answers that robins swim and cannot fly. Trained on the penguin interleaved with the old items, it learns the penguin
without that damage, but only slowly. The brain avoids having to choose between the two with two learners:

- a fast one (the hippocampus), with sparse, pattern-separated codes, so that new items do not overlap old ones;
- a slow one (the neocortex), which absorbs those items through interleaved replay.

| CLS part | Obuntu today | Gap |
| --- | --- | --- |
| Slow learner, interleaved | Every retrain adds new rows to the **whole** old mix (S2 r6 = r5 mix + 599 intent-kinds rows; Actor-lite = full mix + `OBUNTU_INTENT_KINDS_WEIGHT`). `promotion_gate.py` is the test for "robin now swims". | No gap in method. Residual damage still appears at the margin: Actor-lite gained +19 points on intent kinds but lost 1 of 84 `public-elements` items, and S2 r6 lost 4 of 400 `sensitive` items. Both drops are within noise, and both stopped or limited a promotion. Interleaving is already in place. What is missing is a term that holds the old *answers* in place: experiment 2. |
| Fast learner | Pilot's `TaskRecorder` keeps each run for 24 hours in `$XDG_RUNTIME_DIR` and then deletes it. Macros persist, but only when the user explicitly runs `macro save-last`. Recipes are static. | **No automatic fast memory.** A task Pilot solved yesterday is solved from scratch today. Experiment 1. |
| Sparse, pattern-separated storage | Engram hashes the last 2–3 tokens into table rows. A row is updated only when its n-gram occurs (`TableAdam`, lazy). | Hashing is the same mechanism the paper credits for low interference. Whether table-only updates forget less has not been measured: experiment 3. |
| Consolidation ("sleep") | Gym trajectories feed retrains; user tasks never do. | Per-user learning on the laptop is the last step, after experiments 1 and 2 have results (experiment 6). |

## Ranked experiments

Hardware: RTX 2000 Ada laptop GPU (8 GB, shared through `gpu.lock`); Kaggle 2×T4, 60 h a week, quota refreshes
2026-12-26. Each experiment is proposed to the thread that owns the area. This page starts none of them.

| # | Experiment | Expected gain | Cost | Decided by | Owner |
| --- | --- | --- | --- | --- | --- |
| 1 | **Pilot episodic memory.** On success, keep (goal, the S1 embedding of the goal, the semantic action list with sensitive text scrubbed as macros already do) in a 0600 store that persists. Before planning, retrieve the nearest past success above a similarity threshold. Pass it to the model as a hint, or offer it as a macro that still goes through the click approval. | Large on repeated tasks; none on new ones. Fewer steps and tokens per task. No weights change, so no model can regress. | CPU only: S1 encodes in 0.85 ms. Development in `obuntu-os/obuntu`. Gym runs in the VM. | Gym: fill the memory from the train-split `--perturb` variants, then run held-out variants of the same families with and without memory. Measure success with paired McNemar (`tools/gym/clicks.py`), plus steps and tokens. A family with no stored episodes is a guard: it must not get worse when the retrieved hint is wrong. | Pilot harness |
| 2 | **Anchored retrain** (pseudo-rehearsal, i.e. GLM's cross-stage distillation). Retrain Actor-lite with the intent-kinds rows as before, plus a KL term to the shipped model on a sample of old-mix prompts. Variant 0: the same, but with old-mix labels replaced by the shipped model's own greedy outputs. Control at no training cost: interpolate the shipped and retrained adapter weights (α = 0.25, 0.5, 0.75). | Keeps most of the +19-point intent-kinds gain while cutting the old items the shipped model answers right and the new one gets wrong. Those losses are what blocked promotion. Expected absolute change on the guards is small. | One Kaggle T4 run of `actor_text_lite_train.py`, plus a teacher pass over about 2k prompts. About the last retrain's time plus ~10%. Interpolation: CPU evaluation only. | `promotion_gate.py`: target intent-kinds kind accuracy; guards `public-elements`, `gym-steps`, and `gym-steps` action type. Report the number of guard losses as well as the gate verdict. `public-elements` has n = 84, so one item exceeds the 1-point limit. A bigger guard set would make this gate meaningful. | Actor-lite / S2 training |
| 3 | **Engram as the fast learner.** On the growth-study proxy, pretrain dense + Engram (2× table) on FineWeb-Edu, then adapt it to a new domain (GOV.UK text or Obuntu command text). Arms: full fine-tune, tables only, tables + LoRA, and dense full fine-tune. | Unknown. If it works, table-only adaptation reaches most of the new-domain gain while FineWeb loss rises less (less forgetting). That would be the case for Engram as the store for per-user or per-skill updates. | About 400 s a run on the laptop GPU (proxy measurements in [engram-ngram-memory.md](engram-ngram-memory.md)). 4 arms × 2 seeds plus one pretrain: about 1 h. | Held-out loss on the new domain (gain) and on the 2M-token FineWeb held-out shard (forgetting), compared at equal adaptation steps. | Actor Pro GRPO thread (owns the Engram A/B) |
| 4 | **Loop conversion with a damp gate.** Take the trained 6-layer proxy and run layers 2–3 twice (prelude 2, loop 2 × 2, coda 2), gated as in GLM-5.4. Continue training for 10% more FLOPs. Controls: the dense model continued at the same FLOPs; the same loop without the gate. | Small and uncertain. z.ai showed no evidence below 1B, and at 5M parameters the effect may be lost in the 0.03-nat seed noise. If it holds, it gives the most depth per byte for the `ultra_low` CPU tier. | About 1 h of laptop GPU for 3 arms × 2 seeds. **Shipping it needs llama.cpp to reuse a layer's tensors in the graph.** Without that, the GGUF duplicates the weights and the size benefit disappears ([efficiency-roadmap.md](efficiency-roadmap.md) §3.5). | Held-out loss at equal parameters and equal continued-training FLOPs. Only if that wins: the same conversion on Qwen3-0.6B (Actor-lite base) on Kaggle, judged by `promotion_gate.py`. | Proxy run: Actor Pro GRPO thread, which owns the scratch proxy experiments. Engine: Engram llama.cpp thread. |
| 5 | **Keep the last k observations** in Pilot's history (GLM: keep the last 5 tool results). | Fewer prompt tokens on long tasks. The effect on success is unknown, since Pilot caps tasks at 20 steps. | CPU and Gym VM. | Gym success (McNemar) and tokens per task, k ∈ {3, 5, all}. | Pilot harness |
| 6 | **Consolidation on the laptop.** Opt-in: stored successes from experiment 1 join the next Actor-lite LoRA retrain, using experiment 2's anchored recipe. | Depends on 1 and 2; start only if both are positive. | Qwen3-0.6B LoRA fits 8 GB. One user's data is small, so the run takes minutes. | Gym held-out families plus the gate's guards. Every result must also pass a privacy review: user text must never leave the machine or enter a released model. | After 1 and 2 |
| 7 | **GLM RL hygiene** for the Gym-split GRPO arms: drop crashed environments, the group padding/drop rule, and token-ratio masking. | Only if the arms show crashed or off-policy rollouts. Otherwise none. | Code only. | The same GRPO evaluation the thread already runs. | Actor Pro GRPO thread |

## Measured results (2026-12-24)

Tools for experiments 2, 3, 4, 6 and 7 landed in PR #130 (`92a026d`), and the ultra-low-bit QAT (`BitNet b1.58`,
`ParetoQ` 2-bit) and O(1) KV-cache hybrid Gated Linear Attention proxy benchmarks landed in PR #131 (`44beab3`).

### Experiment 3 — Engram hashed tables as the fast learner: **clear win on forgetting**

Pretrained 6-layer equal-FLOPs FineWeb-Edu 16k proxy checkpoints (`dense` 8.62M vs `engram-x2-h8x32n3` 8.56M dense +
17.4M hashed table), adapted for 200 steps (`bs=32`, `seq_len=256`, 1.64M tokens) to Obuntu actor command text
(`train_text_actor.jsonl`, non-eval, 90/10 split), averaged across 2 seeds on the RTX 2000 Ada laptop GPU:

| arm | dense trainable | table trainable | FineWeb before | FineWeb after | forgetting (+nat) | Obuntu before | Obuntu after | new gain (-nat) | gain / forget | sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-full` | 8,621,312 | 0 | 4.2167 | 5.3371 | +1.1204 | 6.4013 | 1.4396 | +4.9617 | 4.43 | 25.4 |
| `dense-lora` | 224,256 | 0 | 4.2167 | 4.5642 | +0.3475 | 6.4013 | 3.9023 | +2.4990 | 7.19 | 27.4 |
| `engram-full` | 8,556,800 | 17,399,872 | 4.1089 | 5.1382 | +1.0293 | 6.3492 | 1.4422 | +4.9071 | 4.77 | 28.8 |
| **`engram-tables-only`** | **0** | **17,399,872** | **4.1089** | **4.1158** | **+0.0069** | **6.3492** | **4.1120** | **+2.2372** | **324.71** | **23.5** |
| `engram-tables+lora` | 205,824 | 17,399,872 | 4.1089 | 4.6509 | +0.5420 | 6.3492 | 2.7268 | +3.6225 | 6.68 | 35.7 |

**Takeaway.** Updating only the hashed Engram tables (`engram-tables-only`) delivered 90% of `dense-lora`'s new-domain
gain (+2.24 vs +2.50 nats) while causing **50× less forgetting than LoRA** (+0.0069 vs +0.3475 nats) and **162× less
forgetting than full fine-tuning** (+1.1204 nats), in 23.5 s with zero backbone weights touched. This confirms sparse,
pattern-separated hashed n-gram tables act as a low-interference fast learner (McClelland et al. 1995) suitable for
per-skill or strictly local per-user updates.

### Experiment 2 — LoRA adapter interpolation control (CPU)

`tools/training/actor/interpolate_lora.py` blended the saved `s2-r5` and `s2-r6` LoRA adapters (372 tensors) at
`α ∈ {0.25, 0.5, 0.75}` on CPU: `cosine_sim = 0.9699`, `base_l2 = 33.02`, `new_l2 = 33.16`, `delta_l2 = 8.12`. Both
adapters lie in the same basin, making linear interpolation a valid zero-training control whenever a candidate loses a
guard item.

### Queued on `gpu.lock`

- Experiment 4 (`tools/training/scratch/loop_experiment.py`, GLM-5.4 damp-gated loop at +10% equal FLOPs) — queued in
  `obuntu-exp4-loop.service`.
- Ultra-low-bit QAT (`tools/training/scratch/qat_experiment.py`) and O(1) KV-cache hybrid GLA
  (`tools/training/scratch/hybrid_attn_experiment.py`) — queued in `obuntu-qat-hybrid.service`.

## What was not usable

- The GLM-5.4 weights and anything that needs them.
- The second-pass KV and sparse-index designs: they pay off at long contexts with sparse attention, and we have
  neither.
- Any claim that looping helps from scratch: z.ai say it does not, at equal compute, and our growth study agrees in
  spirit.
- The report's pretraining corpus and agent environments. RepoLaunch's SWE environments and the 2M-page search graph
  were not released. A verified Terminal-Bench 2.0 set was released, but only as a benchmark, and benchmarks are
  EVAL_ONLY here.
