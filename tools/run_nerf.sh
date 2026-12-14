#!/usr/bin/env bash
# Single NeRF run on the server (detached via `remote.py free`).
set -u
cd /root/nerf_lab
PY=${NERF_PY:-/root/miniconda3/bin/python}
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p runs/nerf
rm -f runs/nerf/DONE runs/nerf/EXIT
$PY -u -m nerf_classic.train --data data/sword --out runs/nerf \
    --iters 30000 --eval-every 5000 --save-every 10000 > runs/nerf/train.log 2>&1
echo $? > runs/nerf/EXIT
touch runs/nerf/DONE
