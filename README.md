# Obuntu AI

**Training harness, synthetic/public dataset builders, offline Gym, benchmarks, and APT model packager for [Obuntu](https://github.com/obuntu-os/obuntu).**

This repository contains **code and documentation only** — never training data, personal captures, screenshots, messages, or model weights. Most models are not published yet; [docs/models/README.md](docs/models/README.md) lists what you can download today. The plan is to publish the built `.deb` packages on the signed `obuntu.dev` APT repository alongside `obuntu-ai`.

## Layout

- `tools/training/` — training, evaluation, CPU QDQ INT8 ONNX optimisation, and export scripts (S1 decision router, Planner S2, Computer-Use Actors, Actor Pointer, OCR, step verifier, screen detector, STT).
- `tools/router/` — local Lite-first specialist mode (`obuntu_router.py`, `specialist_mode.py`, `talk.py`). No cloud route. See [docs/models/specialist-mode.md](docs/models/specialist-mode.md).
- `tools/datasets/` — decontamination, public-dataset mappers, schema definitions, and Obuntu synthetic gap-fillers.
- `tools/gym/` — offline headless practice Gym for computer-use verification and trajectory recording (disposable VMs only, never the user's real desktop or personal apps).
- `tools/bench/` — latency, roofline, and cascade calibration benchmarks, and the intent-kinds eval (setting vs app vs in-app action: [docs/models/intent-kinds.md](docs/models/intent-kinds.md)) and `prompt_opt.py`, the automated prompt search for Actor-lite ([docs/models/prompt-optimisation.md](docs/models/prompt-optimisation.md)).
- `docs/models/` — open-weight model catalog and `.EVAL_ONLY` industry scorecard ([docs/models/README.md](docs/models/README.md)), architecture, cascade policy, and evaluation notes.
- `scripts/build-model-deb.sh` & `scripts/package-models.sh` — package the latest open-weight GGUF/ONNX/CTranslate2 models as `obuntu-model-*.deb` packages for GitHub Releases and the `obuntu.dev` APT repository.

## Running tests

Tools that read Obuntu's OS overlay or VM helper (`overlay/`, `tools/vm/`) look for a sibling `../obuntu` checkout or the `OBUNTU_OS_DIR` environment variable:

```bash
OBUNTU_OS_DIR=/path/to/obuntu python3 tools/datasets/tests/test_generators.py
```

## Privacy rule

Training pipelines must never include personal messages (such as Teams, email, or chat) or real desktop captures. Any opt-in local data capture is restricted strictly to Obuntu's own UI panels and stays local.

## Licence

MIT — see [LICENSE](LICENSE).
