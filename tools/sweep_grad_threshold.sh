#!/bin/bash
# Calibrate gsplat's densification threshold: 3k-step probes, watch how far the
# Gaussian count grows and whether test PSNR beats the fixed-43k baseline.
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
for TH in 1e-3 5e-3; do
  echo "=== threshold $TH $(date)"
  /root/miniconda3/bin/python -u -m gaussian_splatting.train \
    --backend gsplat --data data/real_pos3b --out runs/_probe_$TH --iters 3000 \
    --eval-every 3000 --save-every 0 --grad-threshold $TH \
    --densify-start 300 --densify-every 100 --densify-until 2500 \
    2>&1 | grep -E "densify 2500|\[eval 3000\]|\[final\]"
done
echo "=== sweep done $(date)"
