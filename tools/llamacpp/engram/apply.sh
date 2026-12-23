#!/usr/bin/env bash
# apply.sh LLAMA_CPP_SRC
# Adds Engram n-gram memory to llama.cpp's `llama` architecture (src/models/llama.cpp), makes llama-quantize
# store the Engram table as q4_0 below 6 bpw (src/llama-quant.cpp), and adds one loader flag (TENSOR_LAYER_DEVICE,
# src/llama-model-loader.*) so the table sits on the device of the first Engram layer, and lowers the Vulkan
# split-k threshold on NVIDIA from k = 2048 to 1024 (ggml/src/ggml-vulkan/ggml-vulkan.cpp). Nothing else changes.
# The patch was written and checked against release b13018. It refuses any other version of those files instead of
# half-applying, and a second run is a no-op.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: apply.sh LLAMA_CPP_SRC}
patch="$here/engram-llama.patch"
declare -A base=(  # sha256 of the b13018 files the patch touches
    [src/models/llama.cpp]=55915a644b48b06654ca809e7e7da1bdf014db2aafd1c40d58b525bd86742b32
    [src/llama-quant.cpp]=da780254f8578bb7720ae28849270e0ad9015f59afa843924b71501bcd043d94
    [src/llama-model-loader.h]=a53de8a85c41dd3a2122e55ebaca1423b01d0570ab0c3a43498bdbe24a06d4f0
    [src/llama-model-loader.cpp]=12278e676df787401f9bb32d68b1e643128eb0c1e0ffc8c631d7264d2fb1d166
    [ggml/src/ggml-vulkan/ggml-vulkan.cpp]=c1d983dcffbf01e59343a3dd46540a45cdc5b8836711afe3f061953c088486c8
)
for rel in "${!base[@]}"; do
    [ -f "$src/$rel" ] || { echo "apply.sh: $src/$rel not found (is $src a llama.cpp tree?)" >&2; exit 2; }
done
if grep -q llm_graph_input_llama_engram "$src/src/models/llama.cpp"; then
    # applied before: fine only if it is this version of the patch (it reverses cleanly)
    if patch -d "$src" -p1 -R --dry-run --quiet < "$patch" >/dev/null 2>&1; then
        echo "apply.sh: already applied"; exit 0
    fi
    echo "apply.sh: $src carries an older version of the Engram patch; use a fresh b13018 checkout." >&2
    exit 4
fi
for rel in "${!base[@]}"; do
    have=$(sha256sum "$src/$rel" | cut -d' ' -f1)
    if [ "$have" != "${base[$rel]}" ]; then
        echo "apply.sh: $src/$rel is not the b13018 version the patch was checked against (sha256 $have)." >&2
        echo "apply.sh: port the patch by hand and rerun parity.py before trusting the output." >&2
        exit 3
    fi
done
# patch(1), not git apply: git apply resolves paths against any enclosing repository.
patch -d "$src" -p1 --forward --dry-run --quiet < "$patch" >/dev/null
patch -d "$src" -p1 --forward --quiet < "$patch"
echo "apply.sh: patched $src; rebuild llama.cpp"
