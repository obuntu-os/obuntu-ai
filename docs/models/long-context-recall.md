# Long context in a 7 MB cache: what it remembers

Measured 2026-12-23. Tool: `tools/longctx/window_recall.py`. Model: Qwen2.5-1.5B-Instruct, greedy, fp16, on an
RTX 2000 Ada laptop GPU. Text: FineWeb-Edu.

## The claim

A post about an unreleased method called "Merc" says it shrinks the KV cache about 16,000 times: 4M tokens on
Qwen2.5-1.5B with a 7 MB cache (112 GB in full), about 3.27 GB peak VRAM, and 100% recall. We found no code, paper or
author page for it (searched 2026-12-23), so this page tests the claim's numbers, not Merc itself.

This model stores 28,672 bytes of fp16 cache per token (28 layers x 2 KV heads x 128 x key and value x 2 bytes). So
4,194,304 tokens is 112 GiB, 7 MiB is **exactly 256 tokens**, and 4,194,304 / 256 = 16,384. The numbers match a fixed
256-token window. They don't need any compression.

## A 256-token window reproduces the memory figures and forgets everything

First 4 tokens plus the most recent, older keys dropped, positions shifted back (StreamingLLM style).

| | Claim | Measured |
|---|---|---|
| Tokens streamed | 4M | 4,201,962 (1,902 s, 2,209 tokens/s) |
| Cache peak | 7 MB | 7,340,032 bytes (7 MiB) |
| VRAM peak (PyTorch allocations) | ~3.27 GB | 3.11 GB |
| Recall of facts planted in the stream | 100% | **0 of 250** |
| Same facts repeated just before the question | - | 49 of 50 (the miss was a correct answer cut off by the reply limit) |

This run (seed 0) used a 16-token reply limit, which cut some answers short. None of the 250 misses was the start of a right answer.

## Keeping the text in RAM and looking it up

Recall above zero needs the information to be kept somewhere. Here the 4.2M tokens stay in RAM as text (19 MB) and the
best passages are read into a fresh cache for each question. New questions (seed 1), 50 of each kind, 40-token replies.

| Correct of 50 | Exact words | Value changed 3 times | Reworded | Needs two facts | Counting |
|---|---|---|---|---|---|
| BM25, 256 tokens | 45 | 27 | 0 | 0 | 0 |
| BM25, ask twice, 256 tokens | **48** | **29** | 0 | **14** | 0 |
| BM25 + embeddings, 256 tokens | 42 | 21 | 0 | 0 | 0 |
| BM25 + embeddings, 2,048 tokens | 42 | 5 | 3 | 0 | 0 |
| BM25 + embeddings, ask twice, 2,048 tokens | 42 | 7 | 5 | 2 | 0 |
| No lookup: all in a normal 16k context | 44 | 20 | 5 | 13 | 1 |

"Ask twice" answers once, searches again with that answer, then answers again.

- **"100% recall" depends on the question.** BM25 gets 90-96% of exact-word questions with a 256-token cache. Reworded and
  counting questions stay near zero.
- **The model is often the limit, not the memory.** With 2,048 tokens, search found the latest value 47 times out of 50
  and the model gave it 5 times. Even with everything in a normal 16k context it is weak on all but exact words.
- **More passages made it worse.** On changed values, 256 tokens beat 2,048 (27 against 5): many near-identical
  sentences confuse this model.
- **It is cheap.** Indexing 4.2M tokens took 6-8 s for BM25. Embeddings took 108 s on the GPU and did not pay for themselves here.

Limits of the test: one small model; many planted facts look alike on purpose; stored passages overlap by half, so a
sentence can appear twice, which hurts counting in the 2,048-token arms; the 16k row has far less text to search than
the 4.2M rows; differences of a few answers in 50 are noise. Tool use was not tested.

## For Obuntu

- **Don't chase the cache.** Pilot steps use about 1,000-2,500 tokens, so there is no long cache to shrink.
- **Worth a try: look up old steps.** Pilot's prompts keep only the last 5 to 8 steps. On longer tasks a BM25 lookup over
  earlier steps, giving the model one or two short passages, costs almost nothing. It needs its own test on long Pilot
  tasks before shipping. Keep the passages few, and keep only the latest value of anything that changes.

## Run it

```
python tools/longctx/window_recall.py --device cuda --corpus FINEWEB.parquet --seed 1 \
  --arms bm25,twice,hybrid,hybrid-big,twice-big,full --out lookup.json
python tools/longctx/window_recall.py --device cuda --corpus FINEWEB.parquet --arms window --out window.json   # ~35 min
```

Related: [StreamingLLM](https://arxiv.org/abs/2309.17453), [InfLLM](https://arxiv.org/abs/2402.04617),
[living-kv-cache](https://github.com/helgard-orlm/living-kv-cache) (stores old keys and values in RAM and looks them up).
