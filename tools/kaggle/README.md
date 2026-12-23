# Kaggle GPU Training Runners

Offload long, **100% public + synthetic** training jobs (never personal data) to Kaggle's free GPUs (P100 16 GB / 2x T4 32 GB, 12-hour sessions), then download the trained checkpoints locally for held-out evaluation, GGUF/ONNX export, and `obuntu-model-*.deb` packaging.

## Privacy & Licensing Rules
- Only public datasets (`FineWeb-Edu`, `GOV.UK`, `UK Hansard`, `GroundCUA`, `OS-Atlas Linux`) and synthetic Obuntu generators may ever be run on Kaggle.
- Never upload personal files, screenshots, messages, or `EVAL_ONLY` sets to Kaggle.
- Never commit `~/.kaggle/kaggle.json` or a personal `kernel-metadata.json` to git.

## Setup (Local)

1. Generate an API token from your Kaggle account settings (`~/.kaggle/kaggle.json`) and lock permissions:
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```
2. Install the Kaggle CLI in a local venv (or user site):
   ```bash
   python3 -m pip install --user kaggle
   ```
3. Copy `kernel-metadata.example.json` to a temporary directory outside git, fill in your Kaggle handle, copy `obuntu_enc_v2_train.py` beside it, and push:
   ```bash
   kaggle kernels push -p /tmp/kaggle-obuntu-enc-v2
   ```
4. Pull outputs locally when complete:
   ```bash
   kaggle kernels output <username>/obuntu-enc-v2-pretrain -p ~/obuntu-models/kaggle/obuntu-enc-v2
   ```

## Screen detector (`screen_det_train.py`)

`pack_screen_dataset.py` shrinks the training screens, drops the held-out ones and their near-duplicates, and splits off a
dev set. `screen_det_train.py` then trains two CPU-fast variants side by side on 2 x T4, distilled from the shipped model.
Score the results locally with `tools/bench/screen_det_eval.py`.

## Actor Pro on a Kaggle GPU for Gym train runs (`actor_serve.py`, `actor_proxy.py`)
When the laptop GPU queue is full, Gym **train-split** arms can use a Kaggle GPU for the model while the Gym's throwaway VM stays on the laptop. Held-out Gym families, OSWorld and every other benchmark stay on the local GPU (`EVAL_ONLY`).

1. Upload the Actor Pro GGUF and mmproj as a private dataset (`obuntu-actor-pro-gguf`). Push `actor_serve.py` as a private GPU kernel with internet on and that dataset attached. The kernel builds llama.cpp at a pinned tag, starts `llama-server` with a random API key, and prints `OBUNTU_SERVE url=… key=…` behind a Cloudflare quick tunnel.
2. On the laptop, run `python3 tools/kaggle/actor_proxy.py --kernel <user>/<slug> --port 18080`. It reads the line from the kernel logs and serves the model on 127.0.0.1:18080 only, adding the key.
3. Run the Gym with `--host-model-port 18080`.
