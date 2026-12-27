# obuntu-inferd

In-process engine for the vision actor (GGUF + mmproj) on llama.cpp's libraries: raw RGB24 in over a private
Unix socket, screen point out, with GroundCascade, per-stage timings and the screen's KV cache kept between
questions.

Build against the **same llama.cpp commit the libraries were built from** (`llama-server --version` prints it).
The C structs change between commits, so a different header tree compiles and then misbehaves.

```
cmake -S tools/inferd -B build -DLLAMA_CPP_DIR=<llama.cpp tree> -DLLAMA_LIB_DIR=<folder with libllama.so>
cmake --build build
build/obuntu-inferd -m obuntu-actor-pro-IQ4_XS.gguf --mmproj obuntu-actor-pro-mmproj-q8_0.gguf
```

Protocol (`inferd_client.py`): `u32 length, JSON, u32 length, RGB24` in, `u32 length, JSON` out.
`op` is `ground` (default), `refine` (start from a known point: only the zoom stages run) or `health`.

With `--port N` it also answers the part of llama-server's API that Obuntu uses, on 127.0.0.1 only: `/health`,
`/v1/models` and `/v1/chat/completions` (text and at most one picture as a base64 data URL, optional `logprobs`).
Decoding is always greedy. Anything it cannot do (tools, `response_format`, stop strings, several pictures) gets HTTP 400,
so a client can retry without it. Browsers (requests with an `Origin` header) are refused.

A chat keeps its system prompt in KV when only the screen changes. The last picture's encoding is kept too,
so another question about the same screen with different text in front skips the vision encode (`encode_cached` in `timings`). `--guess N` (off by default) also checks up to N tokens
of wording repeated from earlier answers (`{"action":"click","x":`) per step. The model's own choice always decides, but on
CPU the changed batch shape moved close digit choices on 3 of 4 screens; without it the answers matched llama-server on
4 of 4 with log-probabilities within 0.0004 (2B actor, CPU).

| File | What |
|---|---|
| `chat_api.hpp` | request checks, chat template and repeat guesses of the HTTP endpoint |
| `image_ops.hpp` | crop and bicubic resize, bit-identical to Pillow and libmtmd, AVX2 with a scalar fallback |
| `ground_logic.hpp` | crop geometry, answer parsing and the `(x, y)` answer grammar, checked against `bench_industry.py` |
| `obuntu_inferd.cpp` | model, KV slots, cascade, socket server |

Compare engines with `tools/bench/engine_ab.py`; `bench_industry.py --inferd SOCKET` runs one suite.

Results: [docs/models/inferd.md](../../docs/models/inferd.md).
