#!/usr/bin/env bash
# Instant-NGP run on the server (detached via `remote.py free`).
#   OUT=runs/ngp_fg0 FG=0 ITERS=25000 bash tools/run_ngp.sh
set -u
cd /root/nerf_lab
PY=${NERF_PY:-/root/miniconda3/bin/python}
OUT=${OUT:-runs/ngp}
FG=${FG:-0.5}
ITERS=${ITERS:-25000}
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT"
rm -f "$OUT/DONE" "$OUT/EXIT"
$PY -u -m instant_ngp.train --data data/sword --out "$OUT" \
    --iters "$ITERS" --fg-ratio "$FG" --eval-every 5000 --save-every 10000 \
    > "$OUT/train.log" 2>&1
echo $? > "$OUT/EXIT"
touch "$OUT/DONE"
