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

| File | What |
|---|---|
| `image_ops.hpp` | crop and bicubic resize, bit-identical to Pillow and libmtmd, AVX2 with a scalar fallback |
| `ground_logic.hpp` | crop geometry, answer parsing and the `(x, y)` answer grammar, checked against `bench_industry.py` |
| `obuntu_inferd.cpp` | model, KV slots, cascade, socket server |

Compare engines with `tools/bench/engine_ab.py`; `bench_industry.py --inferd SOCKET` runs one suite.
