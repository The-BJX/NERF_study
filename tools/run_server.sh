#!/usr/bin/env bash
# Server-side driver: 3DGS + Instant-NGP concurrently, then vanilla NeRF once
# NGP has freed its memory (the 4090 cannot hold all three at 512px).
#
# Started detached:
#   setsid nohup bash tools/run_server.sh > runs/_runner.log 2>&1 < /dev/null &
set -u
cd /root/nerf_lab
PY=${NERF_PY:-/root/miniconda3/bin/python}
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

rm -f runs/*/DONE runs/*/EXIT runs/ALL_DONE
mkdir -p runs/ngp runs/3dgs runs/nerf

echo "[runner] start $(date)"

(
  $PY -u -m instant_ngp.train --data data/sword --out runs/ngp \
      --iters 25000 --eval-every 5000 --save-every 10000
  echo $? > runs/ngp/EXIT
  touch runs/ngp/DONE
) > runs/ngp/train.log 2>&1 &
NGP=$!

(
  $PY -u -m gaussian_splatting.train --data data/sword --out runs/3dgs \
      --iters 25000 --max-gaussians 150000 --eval-every 5000 --save-every 10000
  echo $? > runs/3dgs/EXIT
  touch runs/3dgs/DONE
) > runs/3dgs/train.log 2>&1 &
GS=$!

echo "[runner] ngp=$NGP 3dgs=$GS"
wait $NGP
echo "[runner] ngp done $(date)"

(
  $PY -u -m nerf_classic.train --data data/sword --out runs/nerf \
      --iters 30000 --eval-every 10000 --save-every 15000
  echo $? > runs/nerf/EXIT
  touch runs/nerf/DONE
) > runs/nerf/train.log 2>&1 &
NERF=$!

wait $GS $NERF
touch runs/ALL_DONE
echo "[runner] all done $(date)"
