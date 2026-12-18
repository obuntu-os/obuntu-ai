#!/usr/bin/env bash
# Package the latest locally exported Obuntu open-weight models into:
#   1. APT .deb packages (<out>/debs/obuntu-model-*.deb) for the obuntu.dev APT repository
#   2. Standalone industry-standard model files (<out>/release/*) (GGUF, ONNX, Modelfiles, SHA256SUMS)
#      suitable for GitHub Releases, llama.cpp, Ollama, LM Studio, and ONNX Runtime.
#
# Never commits anything to git. Always writes outside the repo (default: $OBUNTU_MODELS_DIR/dist).
#
# Usage:
#   scripts/package-models.sh [--version 0.1.0] [--models-dir DIR] [--out DIR] [MODEL...]
#   Models: s1 s2 actor actor-pro actor-lite actor-pointer ocr screen-det verifier stt-en  (default: all available)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LICENSES_DIR="$REPO_DIR/docs/models/licenses"
BUILD_DEB="$SCRIPT_DIR/build-model-deb.sh"

VERSION="0.1.0"
MODELS_DIR="${OBUNTU_MODELS_DIR:-$HOME/obuntu-models}"
OUT_DIR=""
TARGETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) TARGETS+=("$1"); shift ;;
  esac
done

OUT_DIR="${OUT_DIR:-$MODELS_DIR/dist}"
DEBS_DIR="$OUT_DIR/debs"
REL_DIR="$OUT_DIR/release"
mkdir -p "$DEBS_DIR" "$REL_DIR"

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(s1 s2 actor actor-pro actor-lite actor-pointer ocr screen-det verifier stt-en)
fi

STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "$STAGE_ROOT"' EXIT

sanitize_export_json() {
  local src="$1" dst="$2"
  [[ -f "$src" ]] || return 0
  python3 - "$src" "$dst" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d.pop("adapter", None)
if "base" in d and "/" in str(d["base"]):
    d["base"] = pathlib.Path(str(d["base"])).name
for k in ("gguf", "mmproj"):
    if isinstance(d.get(k), dict) and "path" in d[k]:
        d[k]["file"] = pathlib.Path(d[k].pop("path")).name
pathlib.Path(sys.argv[2]).write_text(json.dumps(d, indent=1) + "\n")
PY
}

pkg_s1() {
  local src="$MODELS_DIR/release/obuntu-s1"
  local from_scratch=1
  if [[ ! -f "$src/s1.int8.onnx" ]]; then
    src="$MODELS_DIR/s1v3-export/onnx"
    from_scratch=0
  fi
  if [[ ! -f "$src/s1.int8.onnx" ]]; then
    echo "[skip] s1: s1.int8.onnx not found in release/obuntu-s1 or s1v3-export/onnx"
    return 0
  fi
  local st="$STAGE_ROOT/s1"
  mkdir -p "$st"
  cp -a "$src/s1.int8.onnx" "$src/labels.json" "$src/tokenizer.json" "$st/"
  if [[ -f "$src/export.json" ]]; then
    sanitize_export_json "$src/export.json" "$st/export.json"
  fi
  if [[ "$from_scratch" -eq 1 ]]; then
    cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-s1.txt"
    cat > "$st/ATTRIBUTION.txt" <<'TXT'
Obuntu S1 Decision Router & Intent Model (Open Weights, 100% trained from scratch)
License: MIT (see LICENSE-s1.txt)
Format: ONNX int8 + HuggingFace tokenizer.json (16,384-token Obuntu BPE vocabulary)
Architecture: 6-layer, d=384, 6-head from-scratch obuntu-enc encoder + multi-task S1 heads
No pretrained third-party model weights.

Pretraining Corpus Attributions (1.46B tokens; all evaluation sets strictly excluded):
  - HuggingFaceFW/fineweb-edu: ODC-By 1.0 (https://opendatacommons.org/licenses/by/1-0/)
  - GOV.UK Content API public guidance: UK Open Government Licence v3.0
    (https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
  - UK Parliament Hansard: Open Parliament Licence v3.0
    (https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/)

Fine-Tuning Dataset Attributions (train/dev splits only; evaluation sets strictly excluded):
  - Obuntu OS action schema & synthetic templates: MIT (obuntu-os/obuntu-ai)
  - SLURP: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — filtered train/dev only
  - Amazon MASSIVE: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — filtered train/dev only
  - HWU64: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — filtered train/dev only
  - CLINC150: CC-BY-3.0 (https://creativecommons.org/licenses/by/3.0/) — filtered train/dev only
  - Snips NLU: CC0-1.0
TXT
  else
    cp -a "$LICENSES_DIR/APACHE-2.0.txt" "$st/LICENSE-APACHE-2.0.txt"
    cat > "$st/ATTRIBUTION.txt" <<'TXT'
Obuntu S1 Decision Router & Intent Model (Open Weights)
License: Apache License 2.0 (see LICENSE-APACHE-2.0.txt)
Format: ONNX int8 + HuggingFace tokenizer.json

Base Model & Modification Notice (Apache-2.0 Section 4):
  Derived from sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0).
  Modifications by Obuntu Contributors: added multi-task routing/intent classification heads,
  fine-tuned on decontaminated synthetic and public command datasets, exported to ONNX and
  quantised to dynamic int8.
TXT
  fi
  "$BUILD_DEB" obuntu-model-s1 "$VERSION" "$st" s1 "$DEBS_DIR" "" \
    "Obuntu S1 on-device decision router and command intent model (ONNX int8)"
  tar -C "$st" -czf "$REL_DIR/obuntu-s1-onnx.tar.gz" .
  echo "[ok] s1 packaged (from_scratch=${from_scratch})"
}

pkg_s2() {
  local src="$MODELS_DIR/release/obuntu-s2"
  local gguf="$src/obuntu-s2-Q4_K_M.gguf"
  if [[ ! -f "$gguf" ]]; then
    echo "[skip] s2: $gguf not found (run tools/training/export_s2.py first)"
    return 0
  fi
  local st="$STAGE_ROOT/s2"
  mkdir -p "$st"
  cp -a "$gguf" "$st/obuntu-s2-Q4_K_M.gguf"
  sanitize_export_json "$src/export.json" "$st/export.json"
  cat > "$st/Modelfile" <<'MF'
FROM ./obuntu-s2-Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
MF
  cat > "$st/ATTRIBUTION.txt" <<'TXT'
Obuntu S2 Task Planner (Open Weights)
License: Apache License 2.0 (see LICENSE-APACHE-2.0.txt)
Format: GGUF (Q4_K_M) — compatible with llama.cpp, Ollama, LM Studio, and Obuntu Pilot

Base Model & Modification Notice (Apache-2.0 Section 4):
  Derived from Qwen/Qwen3.5-2B (Apache-2.0).
  Modifications by Obuntu Contributors: LoRA fine-tuned for structured Obuntu task planning,
  merged into base weights, losslessly pruned of non-Latin multilingual vocabulary tokens for
  English-only efficiency, converted to GGUF, and quantised to Q4_K_M.

Training Dataset Attributions (train splits only; held-out eval sets excluded):
  - Obuntu synthetic planner data: MIT (obuntu-os/obuntu-ai)
  - AndroidControl (Google Research): Apache-2.0
  - Mind2Web (OSU NLP): CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — train split only
  - GUI-Odyssey (OpenGVLab): CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — train split only
  - AgentNet (XLANG Lab): MIT
  - When2Call (NVIDIA): CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/) — train split only
  - ToolACE (Team-ACE): Apache-2.0
  - Glaive Function Calling v2: Apache-2.0
TXT
  cp -a "$LICENSES_DIR/APACHE-2.0.txt" "$st/LICENSE-APACHE-2.0.txt"
  "$BUILD_DEB" obuntu-model-s2 "$VERSION" "$st" s2 "$DEBS_DIR" "" \
    "Obuntu S2 on-device task planner model (GGUF Q4_K_M)"
  cp -a "$gguf" "$REL_DIR/obuntu-s2-Q4_K_M.gguf"
  cp -a "$st/Modelfile" "$REL_DIR/obuntu-s2.Modelfile"
  echo "[ok] s2 packaged"
}

pkg_actor() {
  local src="$MODELS_DIR/release/obuntu-actor"
  local gguf="" mmproj=""
  for cand in "$src/obuntu-actor-Q5_K_M.gguf" "$src/obuntu-actor-Q4_K_M.gguf" "$src/obuntu-actor-Q8_0.gguf"; do
    [[ -f "$cand" ]] && { gguf="$cand"; break; }
  done
  for cand in "$src/obuntu-actor-mmproj-q8_0.gguf" "$src/obuntu-actor-mmproj-f16.gguf"; do
    [[ -f "$cand" ]] && { mmproj="$cand"; break; }
  done
  if [[ -z "$gguf" || -z "$mmproj" ]]; then
    echo "[skip] actor: GGUF or mmproj not found in $src (run tools/training/actor/export_actor.py first)"
    return 0
  fi
  local gguf_base mmproj_base quant_label mm_label
  gguf_base="$(basename "$gguf")"
  mmproj_base="$(basename "$mmproj")"
  quant_label="${gguf_base#obuntu-actor-}"; quant_label="${quant_label%.gguf}"
  mm_label="${mmproj_base#obuntu-actor-mmproj-}"; mm_label="${mm_label%.gguf}"

  # Split language GGUF and vision mmproj into two .debs so every release asset stays fast and well under 2 GiB.
  local st_vis="$STAGE_ROOT/actor-vision"
  mkdir -p "$st_vis"
  cp -a "$mmproj" "$st_vis/$mmproj_base"
  cp -a "$LICENSES_DIR/APACHE-2.0.txt" "$st_vis/LICENSE-vision-APACHE-2.0.txt"
  cat > "$st_vis/ATTRIBUTION-vision.txt" <<TXT
Obuntu Computer-Use Actor Vision Projector (Open Weights)
License: Apache License 2.0 (see LICENSE-vision-APACHE-2.0.txt)
Format: GGUF mmproj (${mm_label}) — vision encoder and multimodal projector from GUI-Owl-1.5-2B (Apache-2.0)
converted to GGUF mmproj format for llama.cpp / Ollama / Obuntu Pilot.
TXT
  "$BUILD_DEB" obuntu-model-actor-vision "$VERSION" "$st_vis" actor "$DEBS_DIR" "" \
    "Obuntu computer-use Actor vision projector (GGUF mmproj ${mm_label})"

  local st="$STAGE_ROOT/actor"
  mkdir -p "$st"
  cp -a "$gguf" "$st/$gguf_base"
  sanitize_export_json "$src/export.json" "$st/export.json"
  cp -a "$LICENSES_DIR/APACHE-2.0.txt" "$st/LICENSE-APACHE-2.0.txt"
  cat > "$st/Modelfile" <<MF
FROM ./${gguf_base}
PARAMETER temperature 0
PARAMETER num_ctx 4096
MF
  cat > "$st/ATTRIBUTION.txt" <<TXT
Obuntu Computer-Use Actor (Open Weights)
License: Apache License 2.0 (see LICENSE-APACHE-2.0.txt)
Format: GGUF (${quant_label} + mmproj ${mm_label}) — compatible with llama.cpp (llama-server --mmproj), Ollama, and Obuntu Pilot

Base Model & Modification Notice (Apache-2.0 Section 4):
  Derived from mPLUG/GUI-Owl-1.5-2B (Apache-2.0, Qwen3-VL architecture).
  Modifications by Obuntu Contributors: LoRA fine-tuned for Obuntu Pilot JSON actions and Linux
  desktop grounding, merged into base weights, losslessly pruned of non-Latin multilingual
  vocabulary tokens for English-only efficiency, converted to GGUF, and quantised to ${quant_label}.

Training Dataset Attributions (train splits only; all eval/benchmark sets strictly excluded):
  - ServiceNow/GroundCUA: MIT (held-out apps excluded from training)
  - OS-Atlas Linux Desktop subset: Apache-2.0
  - Obuntu Gym synthetic trajectories: MIT (obuntu-os/obuntu-ai)
TXT
  "$BUILD_DEB" obuntu-model-actor "$VERSION" "$st" actor "$DEBS_DIR" "obuntu-model-actor-vision (= ${VERSION})" \
    "Obuntu on-device computer-use Actor model (GGUF ${quant_label})"
  # Keep only the latest Actor GGUF + mmproj in standalone release directory
  rm -f "$REL_DIR"/obuntu-actor-Q*.gguf "$REL_DIR"/obuntu-actor-mmproj-*.gguf "$REL_DIR"/obuntu-actor-f16.gguf "$REL_DIR"/obuntu-actor-bf16.gguf
  cp -a "$gguf" "$REL_DIR/$gguf_base"
  cp -a "$mmproj" "$REL_DIR/$mmproj_base"
  cp -a "$st/Modelfile" "$REL_DIR/obuntu-actor.Modelfile"
  echo "[ok] actor (${quant_label}) + actor-vision (${mm_label}) packaged"
}

pkg_actor_pro() {
  local src="$MODELS_DIR/release/obuntu-actor-pro"
  [[ -d "$src" ]] || src="$MODELS_DIR/actor-pro/gguf"
  local gguf="" mmproj=""
  for cand in "$src/obuntu-actor-pro-IQ4_XS.gguf" "$src/obuntu-actor-pro-Q4_K_M.gguf" "$src/obuntu-actor-pro-Q5_K_M.gguf"; do
    [[ -f "$cand" ]] && { gguf="$cand"; break; }
  done
  for cand in "$src/obuntu-actor-pro-mmproj-q8_0.gguf" "$src/obuntu-actor-pro-mmproj-f16.gguf"; do
    [[ -f "$cand" ]] && { mmproj="$cand"; break; }
  done
  if [[ -z "$gguf" || -z "$mmproj" ]]; then
    echo "[skip] actor-pro: GGUF or mmproj not found in $src"
    return 0
  fi
  local gguf_base mmproj_base quant_label mm_label
  gguf_base="$(basename "$gguf")"
  mmproj_base="$(basename "$mmproj")"
  quant_label="${gguf_base#obuntu-actor-pro-}"; quant_label="${quant_label%.gguf}"
  mm_label="${mmproj_base#obuntu-actor-pro-mmproj-}"; mm_label="${mm_label%.gguf}"

  local st_vis="$STAGE_ROOT/actor-pro-vision"
  mkdir -p "$st_vis"
  cp -a "$mmproj" "$st_vis/$mmproj_base"
  cp -a "$LICENSES_DIR/MIT.txt" "$st_vis/LICENSE-actor-pro-vision.txt"
  cat > "$st_vis/ATTRIBUTION-vision.txt" <<TXT
Obuntu Pro Computer-Use Actor Vision Projector (Open Weights)
License: MIT (see LICENSE-actor-pro-vision.txt)
Format: GGUF mmproj (${mm_label}) — vision encoder and multimodal projector from mPLUG/GUI-Owl-1.5-4B-Instruct (MIT)
converted to GGUF mmproj format for llama.cpp / Ollama / Obuntu Pilot.
TXT
  "$BUILD_DEB" obuntu-model-actor-pro-vision "$VERSION" "$st_vis" actor-pro "$DEBS_DIR" "" \
    "Obuntu Pro 4B computer-use Actor vision projector (GGUF mmproj ${mm_label})"

  local st="$STAGE_ROOT/actor-pro"
  mkdir -p "$st"
  cp -a "$gguf" "$st/$gguf_base"
  sanitize_export_json "$src/export.json" "$st/export.json"
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-actor-pro.txt"
  cat > "$st/Modelfile" <<MF
FROM ./${gguf_base}
PARAMETER temperature 0
PARAMETER num_ctx 4096
MF
  cat > "$st/ATTRIBUTION.txt" <<TXT
Obuntu Pro Computer-Use Actor (4B Open Weights)
License: MIT (see LICENSE-actor-pro.txt)
Format: GGUF (${quant_label} + mmproj ${mm_label}) — compatible with llama.cpp (llama-server --mmproj), Ollama, and Obuntu Pilot

Base Model & Modifications:
  Derived from mPLUG/GUI-Owl-1.5-4B-Instruct (MIT, Qwen3-VL architecture).
  Modifications by Obuntu Contributors: 4-bit QLoRA fine-tuned for Obuntu Pilot JSON actions,
  relative spatial reasoning, multi-scale zoomed crop grounding, and pro desktop components,
  merged into base weights, losslessly pruned of non-Latin multilingual vocabulary tokens for
  English-only efficiency, converted to GGUF, and quantised to ${quant_label}.

Training Dataset Attributions (train splits only; all eval/benchmark sets strictly excluded):
  - ServiceNow/GroundCUA: MIT (6 held-out apps excluded from training)
  - xlangai/Jedi (component_v1_130k, doc_scroll, ethercalc, os_layout): Apache-2.0
  - OS-Atlas Linux Desktop subset: Apache-2.0
  - Obuntu Gym & synthetic spatial/crop generators: MIT (obuntu-os/obuntu-ai)
TXT
  "$BUILD_DEB" obuntu-model-actor-pro "$VERSION" "$st" actor-pro "$DEBS_DIR" "obuntu-model-actor-pro-vision (= ${VERSION})" \
    "Obuntu Pro 4B on-device computer-use Actor model (GGUF ${quant_label})"
  rm -f "$REL_DIR"/obuntu-actor-pro-Q*.gguf "$REL_DIR"/obuntu-actor-pro-IQ*.gguf "$REL_DIR"/obuntu-actor-pro-mmproj-*.gguf
  cp -a "$gguf" "$REL_DIR/$gguf_base"
  cp -a "$mmproj" "$REL_DIR/$mmproj_base"
  cp -a "$st/Modelfile" "$REL_DIR/obuntu-actor-pro.Modelfile"
  echo "[ok] actor-pro (${quant_label}) + actor-pro-vision (${mm_label}) packaged"
}

pkg_actor_lite() {
  local src="$MODELS_DIR/release/obuntu-actor-text-lite"
  local gguf="$src/obuntu-actor-lite-Q4_K_M.gguf"
  if [[ ! -f "$gguf" ]]; then
    echo "[skip] actor-lite: $gguf not found"
    return 0
  fi
  local st="$STAGE_ROOT/actor-lite"
  mkdir -p "$st"
  cp -a "$gguf" "$st/obuntu-actor-lite-Q4_K_M.gguf"
  sanitize_export_json "$src/export.json" "$st/export.json"
  cp -a "$LICENSES_DIR/APACHE-2.0.txt" "$st/LICENSE-APACHE-2.0.txt"
  cat > "$st/Modelfile" <<'MF'
FROM ./obuntu-actor-lite-Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
MF
  local base_model="Qwen/Qwen2.5-0.5B-Instruct"
  if [[ -f "$src/export.json" ]]; then
    base_model="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("base_model","Qwen/Qwen2.5-0.5B-Instruct"))' "$src/export.json" 2>/dev/null || echo "Qwen/Qwen2.5-0.5B-Instruct")"
  fi
  cat > "$st/ATTRIBUTION.txt" <<TXT
Obuntu Lightweight English Text-Element Actor (Open Weights)
License: Apache License 2.0 (see LICENSE-APACHE-2.0.txt)
Format: GGUF (Q4_K_M) — compatible with llama.cpp, Ollama, LM Studio, and Obuntu Pilot TextOnlyPlanner

Base Model & Modification Notice (Apache-2.0 Section 4):
  Derived from ${base_model} (Apache-2.0).
  Modifications by Obuntu Contributors: LoRA fine-tuned for Obuntu Pilot text-only element
  selection and native Linux desktop actions, merged into base weights, losslessly pruned of
  non-Latin multilingual vocabulary tokens for English-only efficiency, converted to GGUF,
  and quantised to Q4_K_M.

Training Dataset Attributions (train splits only; all eval/benchmark sets strictly excluded):
  - ServiceNow/GroundCUA element lists: MIT (held-out apps excluded from training)
  - Obuntu Gym synthetic trajectories: MIT (obuntu-os/obuntu-ai)
TXT
  "$BUILD_DEB" obuntu-model-actor-lite "$VERSION" "$st" actor-lite "$DEBS_DIR" ""     "Obuntu lightweight English CPU computer-use Actor model (GGUF Q4_K_M)"
  rm -f "$REL_DIR"/obuntu-actor-lite-*.gguf
  cp -a "$gguf" "$REL_DIR/obuntu-actor-lite-Q4_K_M.gguf"
  cp -a "$st/Modelfile" "$REL_DIR/obuntu-actor-lite.Modelfile"
  echo "[ok] actor-lite packaged"
}

pkg_actor_pointer() {
  local src="$MODELS_DIR/release/obuntu-actor-pointer"
  if [[ ! -f "$src/obuntu-actor-pointer.int8.onnx" || ! -f "$src/tokenizer.json" ]]; then
    echo "[skip] actor-pointer: $src/obuntu-actor-pointer.int8.onnx not found"
    return 0
  fi
  local st="$STAGE_ROOT/actor-pointer"
  mkdir -p "$st"
  cp -a "$src/obuntu-actor-pointer.int8.onnx" "$src/tokenizer.json" "$st/"
  if [[ -f "$src/export.json" ]]; then
    sanitize_export_json "$src/export.json" "$st/export.json"
  fi
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-actor-pointer.txt"
  cat > "$st/ATTRIBUTION.txt" <<'TXT'
Obuntu Fast UI Element Selector (obuntu-actor-pointer, Open Weights, 100% trained from scratch)
License: MIT (see LICENSE-actor-pointer.txt)
Format: ONNX int8 + HuggingFace tokenizer.json
Architecture: Cross-encoder element scorer built on Obuntu's 100% from-scratch obuntu-enc encoder.
No pretrained third-party model weights.

Pretraining Corpus Attributions (1.46B tokens; all evaluation sets strictly excluded):
  - HuggingFaceFW/fineweb-edu: ODC-By 1.0 (https://opendatacommons.org/licenses/by/1-0/)
  - GOV.UK Content API public guidance: UK Open Government Licence v3.0
  - UK Parliament Hansard: Open Parliament Licence v3.0

Fine-Tuning Dataset Attributions (train splits only; held-out apps strictly excluded):
  - ServiceNow/GroundCUA element screens: MIT (6 held-out apps excluded from training)
  - Obuntu synthetic element screens: MIT (obuntu-os/obuntu-ai)
TXT
  "$BUILD_DEB" obuntu-model-actor-pointer "$VERSION" "$st" actor-pointer "$DEBS_DIR" "" \
    "Obuntu fast 100% from-scratch CPU UI element selector (ONNX int8)"
  tar -C "$st" -czf "$REL_DIR/obuntu-actor-pointer-onnx.tar.gz" .
  echo "[ok] actor-pointer packaged"
}

pkg_ocr() {
  local src="$MODELS_DIR/ocr"
  if [[ ! -f "$src/obuntu-ocr-rec-v1.onnx" || ! -f "$src/obuntu-ocr-rec-v1.json" ]]; then
    echo "[skip] ocr: $src/obuntu-ocr-rec-v1.onnx not found"
    return 0
  fi
  local st="$STAGE_ROOT/ocr"
  mkdir -p "$st"
  cp -a "$src/obuntu-ocr-rec-v1.onnx" "$src/obuntu-ocr-rec-v1.json" "$st/"
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-ocr.txt"
  cat > "$st/ATTRIBUTION-ocr.txt" <<'TXT'
Obuntu Screen OCR Text Recogniser (Open Weights, 100% trained from scratch)
License: MIT (see LICENSE-ocr.txt)
Format: ONNX (CRNN + CTC)
Training sources: synthetic Linux UI font renders (MIT), GroundCUA cropped UI labels (MIT),
OS-Atlas Linux cropped UI labels (Apache-2.0). No pretrained third-party weights.
TXT
  "$BUILD_DEB" obuntu-model-ocr "$VERSION" "$st" screen "$DEBS_DIR" "" \
    "Obuntu on-device screen text recogniser model (ONNX)"
  cp -a "$src/obuntu-ocr-rec-v1.onnx" "$REL_DIR/obuntu-ocr-rec.onnx"
  cp -a "$src/obuntu-ocr-rec-v1.json" "$REL_DIR/obuntu-ocr-rec.json"
  echo "[ok] ocr packaged"
}

pkg_screen_det() {
  local src="$MODELS_DIR/screen"
  if [[ ! -f "$src/obuntu-screen-det-v1.onnx" || ! -f "$src/obuntu-screen-det-v1.json" ]]; then
    echo "[skip] screen-det: $src/obuntu-screen-det-v1.onnx not found"
    return 0
  fi
  local st="$STAGE_ROOT/screen-det"
  mkdir -p "$st"
  cp -a "$src/obuntu-screen-det-v1.onnx" "$src/obuntu-screen-det-v1.json" "$st/"
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-screen-det.txt"
  cat > "$st/ATTRIBUTION-screen-det.txt" <<'TXT'
Obuntu Screen UI Element Detector (Open Weights, 100% trained from scratch)
License: MIT (see LICENSE-screen-det.txt)
Format: ONNX (CenterNet-style detector)
Training sources: ServiceNow/GroundCUA bounding boxes (MIT), OS-Atlas Linux bounding boxes (Apache-2.0).
No pretrained third-party weights.
TXT
  "$BUILD_DEB" obuntu-model-screen-det "$VERSION" "$st" screen "$DEBS_DIR" "" \
    "Obuntu on-device UI element detector model (ONNX)"
  cp -a "$src/obuntu-screen-det-v1.onnx" "$REL_DIR/obuntu-screen-det.onnx"
  cp -a "$src/obuntu-screen-det-v1.json" "$REL_DIR/obuntu-screen-det.json"
  echo "[ok] screen-det packaged"
}

pkg_verifier() {
  local src="$MODELS_DIR/verifier"
  if [[ ! -f "$src/verifier-v1.json" ]]; then
    echo "[skip] verifier: $src/verifier-v1.json not found"
    return 0
  fi
  local st="$STAGE_ROOT/verifier"
  mkdir -p "$st"
  cp -a "$src/verifier-v1.json" "$st/"
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-verifier.txt"
  cat > "$st/ATTRIBUTION.txt" <<'TXT'
Obuntu Pilot Step & Goal Verifier (Open Weights, 100% trained from scratch)
License: MIT (see LICENSE-verifier.txt)
Format: JSON linear/MLP weights
Training sources: synthetic Obuntu Gym trajectories (MIT, train split only). No pretrained third-party weights.
TXT
  "$BUILD_DEB" obuntu-model-verifier "$VERSION" "$st" verifier "$DEBS_DIR" "" \
    "Obuntu on-device computer-use step and goal verifier model"
  cp -a "$src/verifier-v1.json" "$REL_DIR/obuntu-verifier.json"
  echo "[ok] verifier packaged"
}

pkg_stt_en() {
  local src="$MODELS_DIR/stt-en"
  if [[ ! -f "$src/model.bin" || ! -f "$src/config.json" ]]; then
    echo "[skip] stt-en: $src/model.bin not found"
    return 0
  fi
  local st="$STAGE_ROOT/stt-en"
  mkdir -p "$st"
  for f in config.json model.bin preprocessor_config.json tokenizer.json vocabulary.json; do
    [[ -f "$src/$f" ]] && cp -a "$src/$f" "$st/"
  done
  cp -a "$LICENSES_DIR/MIT.txt" "$st/LICENSE-stt-en.txt"
  local stt_base="distil-whisper/distil-small.en"
  if [[ -f "$src/metrics.json" ]]; then
    stt_base="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("base_model","distil-whisper/distil-small.en"))' "$src/metrics.json" 2>/dev/null || echo "distil-whisper/distil-small.en")"
  fi
  cat > "$st/ATTRIBUTION.txt" <<TXT
Obuntu English Speech-to-Text Specialist (obuntu-stt-en, Open Weights)
License: MIT (see LICENSE-stt-en.txt)
Format: CTranslate2 int8 (drop-in compatible with faster-whisper and Obuntu Dictation)
Modular per-language design: English-only specialist; additional language packs ship separately.

Base Model & Modifications:
  Derived from ${stt_base} (MIT).
  Modifications by Obuntu Contributors: attention-only LoRA fine-tuned on decontaminated
  English speech including British English voice-assistant phrasing, merged into base weights,
  and converted to CTranslate2 int8.

Training Dataset Attributions (train splits only; all eval/benchmark sets strictly excluded):
  - OpenSLR LibriSpeech ASR (train-clean-100): CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
  - PolyAI MInDS-14 (en-GB / en-US / en-AU train split): CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
TXT
  "$BUILD_DEB" obuntu-model-stt-en "$VERSION" "$st" stt-en "$DEBS_DIR" "" \
    "Obuntu English on-device Speech-to-Text model (CTranslate2 int8, faster-whisper)"
  tar -C "$st" -czf "$REL_DIR/obuntu-stt-en-ct2-int8.tar.gz" .
  echo "[ok] stt-en packaged"
}

for t in "${TARGETS[@]}"; do
  case "$t" in
    s1) pkg_s1 ;;
    s2) pkg_s2 ;;
    actor) pkg_actor ;;
    actor-pro) pkg_actor_pro ;;
    actor-lite) pkg_actor_lite ;;
    actor-pointer) pkg_actor_pointer ;;
    ocr) pkg_ocr ;;
    screen-det) pkg_screen_det ;;
    verifier) pkg_verifier ;;
    stt-en) pkg_stt_en ;;
    *) echo "Unknown model target: $t" >&2; exit 2 ;;
  esac
done

# Copy built .debs alongside raw standard artifacts and generate SHA256SUMS for release verification
cp -a "$DEBS_DIR"/obuntu-model-*.deb "$REL_DIR/" 2>/dev/null || true
(
  cd "$REL_DIR"
  rm -f SHA256SUMS
  if compgen -G "*" >/dev/null; then
    sha256sum -- * > SHA256SUMS
  fi
)

echo "Packaged artifacts in: $OUT_DIR"
ls -lh "$DEBS_DIR" "$REL_DIR"
