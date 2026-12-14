#!/bin/bash
# Longer run: textured sky + cylinder prior, 60k steps (the 12k ablation gave 31.55).
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
echo "[long] start $(date)"
/root/miniconda3/bin/python -u -m instant_ngp.train --data data/real_pos3b_sky --out runs/long_sky_prior \
  --iters 60000 --eval-every 10000 --save-every 0 --fg-ratio 0 --sky \
  --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01 \
  > /tmp/long_sky.log 2>&1
echo "[long] done $(date)"
