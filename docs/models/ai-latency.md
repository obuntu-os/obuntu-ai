# AI latency: where the time goes, and what was changed

Measured on the development laptop (Intel 28-thread CPU, desktop idle, other background jobs running, so numbers are noisy by ±20%) with `python3 tools/bench/ai_latency.py` (reads only: no clicks, no keys, no screenshots of the real screen, no clipboard; the Pilot loop runs in a throw-away HOME with fake model/screen/actuator; the screen detector is timed on a synthetic picture). Medians.

| Step | Before | After | What changed |
|---|---|---|---|
| Voice command -> S1 decision, voice listener (model resident) | 4.4 ms | 4.5 ms | nothing needed: the listener already kept S1 loaded |
| S1 asked from a **new process** (Pilot CLI, AI task router, `obuntu-computer`, any script): binary `classify` | 395-415 ms | ~8 ms | shared per-user daemon `obuntu-s1 daemon` (started at login, or on demand; `classify` and the Python client use its private socket) |
| ... same, whole fresh Python process incl. imports | 473-484 ms | 110 ms | same (Python start-up + imports are now most of it) |
| Daemon start (once per login, off the hot path) | - | ~400 ms + ~70 MB; exits after 2 h idle | `exec-once = obuntu-s1 daemon --idle-exit 7200` |
| Screen element detector, per screen (1920x1080, 8 threads, warm) | 529 ms (329 ms in the controlled held-out run) | 269 ms (168 ms controlled; 95 ms at 768 px) | input no longer padded to a 1024x1024 square (fully convolutional net: same boxes, recall 0.670 vs 0.665 on 80 held-out screens), half the cores up to 8 threads (was 4); `OBUNTU_SCREEN_DET_SIZE=768` trades a little recall for another 1.7x |
| Perception snapshot, agent layer off | 85 ms | 85 ms | unchanged |
| Perception snapshot, agent layer on (own process, then stopped) | 59 ms | 59 ms | not made the default: saves ~25 ms of a 3-20 s step and costs ~36 MB plus toolkit accessibility switched on for every app |
| Obuntu UI self-description read (`qs ipc call ui describe`) | 57 ms | 57 ms | 49 ms of it is starting the `qs` client itself; it is the floor of every perception call |
| Pilot loop overhead per step (excluding model, screen, actuator) | 13.7 ms | 13.7 ms | nothing to win: the loop is not the bottleneck |
| Fixed waits per step | 250 ms after each action + settle (0 with the agent layer, 150-450 ms + captures without) | unchanged | removing them risks reading a half-updated screen |
| Model call per step | 8-20 s (`claude -p`), ~3 s local VLM | **skipped for every request S1 answers alone** | decision-model cascade, docs/models/cascade.md |
| Python start-up on hot paths | bare 27 ms; `voice.router` 57; `computer.perception` 176; `computer.agent` 195 | same | not touched (S1 / cascade import adds ~10 ms) |

## What dominates

A Pilot step is the model call (3-20 s) plus reading the screen (60-100 ms with the accessibility tree, +0.17-0.5 s with the detector or OCR, +~3 s for a local screenshot model). Everything on this page is below 1% of a step except the 400 ms model load that every new process used to pay, the detector and the LLM call itself. So the biggest wins are (1) the resident S1 and (2) not calling the LLM at all when the decision model is sure (about 57% of Obuntu's own one-step commands; about 1 in 50 of arbitrary real requests, which are mostly not Obuntu actions).

## GUI-Owl-1.5 2B on the GPU (llama.cpp, RTX 2000 Ada 8 GB)

`tools/bench/owl_gpu_bench.py`: llama-server (CUDA build, own process, stopped afterwards) with the converted GGUFs and the mmproj, 100 screens sampled evenly from Obuntu's own grounding set (EVAL_ONLY: used only to compare engine settings, nothing was trained or tuned on it). Accuracy = the predicted click lands inside the target box. With n=100 the noise is about +-3.5 points, so only the big differences count.

| Setting | Grounding accuracy (100 held-back Obuntu screens) | Seconds per screen (median) | VRAM |
|---|---|---|---|
| Q8_0, flash-attn, full 1920x1080 | 86 % | 2.28 s | 4096 MiB |
| Q4_K_M, flash-attn, full size | 82 % | 2.32 s | 3406 MiB |
| Q4_K_M, no flash-attn, full size | 84 % | 5.83 s | 7746 MiB |
| Q4_K_M, flash-attn, 8-bit KV cache | 81 % | 2.24 s | 3004 MiB |
| Q4_K_M, image long edge 1280 | 78 % | 0.78 s | 3362 MiB |
| Q4_K_M, image long edge 1024 | 78 % | 0.51 s | 3350 MiB |
| Q4_K_M, image long edge 768 | 74 % | 0.33 s | 3300 MiB |
| **Q8_0, flash-attn, image long edge 1536 (new default)** | 87 % | 1.26 s | 4068 MiB |
| Q8_0, image long edge 1280 | 79 % | 0.80 s | 4052 MiB |
| Q8_0, image long edge 1024 | 81 % | 0.56 s | 4040 MiB |

What it shows: (1) **flash attention is worth 2.5x** (no flash-attn: 5.8 s and nearly all 8 GB); (2) the time is the image, not the answer (about 2,100 image tokens at full size, ~1,000 prompt tokens/s): cutting the long edge cuts time almost in proportion; (3) Q4_K_M is no faster than Q8_0 here (the image encoding dominates) and 4 points less accurate, so Q8_0 stays; (4) an 8-bit KV cache saves ~0.4 GB and nothing else; (5) below 1536 px accuracy drops by 6-8 points on small controls, so 1536 is the knee: **Q8_0 + flash attention + image long edge 1536 = 87 % at 1.26 s per screen, versus 86 % at 2.28 s** (1.8x faster, same accuracy). That is now the default profile for the 2B model (`overlay/usr/share/obuntu/ai/gui-owl-2b-profile.json`; llama-server flags and image size). It is a profile file only: nothing in Obuntu serves the 2B model yet (the catalogue has the 4B/8B/32B entries), and the local VLM provider still sends images with a 1280 px long edge, which this test says is a bad size for the 2B model. To be revisited once the fine-tuned actor exists. Custom kernels: not warranted, since llama.cpp's CUDA path is already at full GPU utilisation during the encode and the cost is the token count.
