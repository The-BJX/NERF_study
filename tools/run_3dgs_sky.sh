#!/bin/bash
# 3DGS (gsplat) baseline on the sky dataset - fair comparison with the NGP runs.
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
echo "[3dgs] start $(date)"
rm -rf runs/_smoke_gs_sky
/root/miniconda3/bin/python -u -m gaussian_splatting.train \
  --backend gsplat --sky --data data/real_pos3b_sky --out runs/3dgs_gsplat_sky \
  --iters 30000 --eval-every 4000 --save-every 0 --densify-until 0 \
  > /tmp/3dgs_sky.log 2>&1
echo "[3dgs] done $(date)"
