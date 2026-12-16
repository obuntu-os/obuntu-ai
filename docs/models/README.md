# Obuntu Open-Weight Models

All Obuntu models are trained on openly licensed public datasets and synthetic Obuntu Gym trajectories, and released as **open weights** in industry-standard formats (**GGUF** for LLMs/VLMs, **ONNX** for fast CPU perception/routing) alongside signed `obuntu-model-*` APT packages for the `obuntu.dev` repository.

Only the **latest** build of each model is published prior to the first official release. Model weights are never committed to git; they are distributed via GitHub Releases on `obuntu-os/obuntu-ai` and automatically mirrored into Obuntu's signed APT repository (`obuntu.dev`).

## Model Catalog (Latest)

| Model | APT Package | Format | Size | Compatible Harnesses | Purpose | Licence |
|---|---|---|---|---|---|---|
| **Obuntu S1** | `obuntu-model-s1` | ONNX (int8) | ~23 MB | ONNX Runtime, `obuntu-s1` | Ultra-fast (< 3 ms CPU) voice/command decision router & intent classifier | Apache-2.0 / MIT |
| **Obuntu S2** | `obuntu-model-s2` | GGUF (`Q4_K_M`) | ~1.2 GB | `llama.cpp`, Ollama, LM Studio, Pilot | On-device multi-step task planner (100% valid JSON on CPU smoke suite) | Apache-2.0 |
| **Obuntu Actor** | `obuntu-model-actor` (+ `obuntu-model-actor-vision`) | GGUF (`Q8_0` + `mmproj` f16) | ~1.7 GB + 0.8 GB | `llama-server --mmproj`, Ollama, Pilot | Multimodal desktop computer-use actor & UI element grounder | Apache-2.0 |
| **Obuntu OCR** | `obuntu-model-ocr` | ONNX (CRNN+CTC) | ~5.8 MB | ONNX Runtime, Pilot | From-scratch UI screen text recogniser (2.2% CER, 4 ms/crop CPU) | MIT |
| **Obuntu Screen Det** | `obuntu-model-screen-det` | ONNX (CenterNet) | ~7.2 MB | ONNX Runtime, Pilot | From-scratch UI element bounding-box detector (~190 ms CPU) | MIT |
| **Obuntu Verifier** | `obuntu-model-verifier` | JSON weights | ~5 KB | Pure Python / Pilot | Step-worked & goal-done screen verifier (94% AUC) | MIT |

## Installing via APT (Obuntu)

```bash
sudo apt update
sudo apt install obuntu-model-s1 obuntu-model-s2 obuntu-model-actor obuntu-model-ocr obuntu-model-screen-det obuntu-model-verifier
```

## Using with Standard Harnesses (GGUF)

### llama.cpp (`llama-server`)

```bash
# Planner (S2)
llama-server -m /usr/share/obuntu/models/s2/obuntu-s2-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096 --jinja

# Computer-use Actor (vision + grounding)
llama-server \
  -m /usr/share/obuntu/models/actor/obuntu-actor-Q8_0.gguf \
  --mmproj /usr/share/obuntu/models/actor/obuntu-actor-mmproj-f16.gguf \
  --host 127.0.0.1 --port 8081 -c 4096 --flash-attn on
```

### Ollama

```bash
ollama create obuntu-s2 -f /usr/share/obuntu/models/s2/Modelfile
ollama create obuntu-actor -f /usr/share/obuntu/models/actor/Modelfile
```

## Building Packages Locally

```bash
scripts/package-models.sh --version 0.1.0 --models-dir ~/obuntu-models --out ~/obuntu-models/dist
```
