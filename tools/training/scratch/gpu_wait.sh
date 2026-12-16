#!/usr/bin/env bash
# Run a GPU job on the shared NVIDIA GPU once enough memory is free; resume after pauses.
#
#   tools/training/scratch/gpu_wait.sh <python script> [args...]
#
# Polls `nvidia-smi --query-gpu=memory.used,memory.total` every 5 minutes until >= NEED_MB (default
# 1536) MiB are free, then runs the script (CUDA_VISIBLE_DEVICES=0, nice 19, idle I/O, <= 6 CPU threads).
# The script caps its own GPU memory share. Exit code 75 means "out of GPU memory, checkpoint saved":
# wait again and re-run with --resume. Any other code ends.
set -u
PY=/root/obuntu-models/venv/bin/python
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
NEED_MB=${NEED_MB:-1536}
busy() {
    local used total
    IFS=', ' read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
    [ $((total - used)) -lt "$NEED_MB" ]
}
extra=()
while :; do
    while busy; do
        echo "$(date -Is) gpu memory short: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
        sleep 300
    done
    echo "$(date -Is) gpu free: starting $*"
    nice -n 19 ionice -c3 "$PY" "$@" "${extra[@]}"
    rc=$?
    [ "$rc" -eq 75 ] || exit "$rc"
    extra=(--resume)
    sleep 300
done
