#!/usr/bin/env bash
# apply.sh LLAMA_CPP_SRC
# Adds Engram n-gram memory to llama.cpp's `llama` architecture (src/models/llama.cpp only).
# The patch was written and checked against release b13018; it refuses any other version of that file
# instead of half-applying, and a second run is a no-op.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: apply.sh LLAMA_CPP_SRC}
f="$src/src/models/llama.cpp"
patch="$here/engram-llama.patch"
base=55915a644b48b06654ca809e7e7da1bdf014db2aafd1c40d58b525bd86742b32  # b13018 src/models/llama.cpp

[ -f "$f" ] || { echo "apply.sh: $f not found (is $src a llama.cpp tree?)" >&2; exit 2; }
if grep -q llm_graph_input_llama_engram "$f"; then
    echo "apply.sh: already applied"; exit 0
fi
have=$(sha256sum "$f" | cut -d' ' -f1)
if [ "$have" != "$base" ]; then
    echo "apply.sh: $f is not the b13018 version the patch was checked against (sha256 $have)." >&2
    echo "apply.sh: port the patch by hand and rerun parity.py before trusting the output." >&2
    exit 3
fi
# patch(1), not git apply: git apply resolves paths against any enclosing repository.
patch -d "$src" -p1 --forward --dry-run --quiet < "$patch" >/dev/null
patch -d "$src" -p1 --forward --quiet < "$patch"
echo "apply.sh: patched $f; rebuild llama.cpp"
