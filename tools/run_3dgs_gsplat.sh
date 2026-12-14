#!/bin/bash
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
echo "[gs] start 
/12/2026 19:12:33"
/root/miniconda3/bin/python -u -m gaussian_splatting.train --backend gsplat --data data/real_pos3b --out runs/3dgs_gsplat --iters 30000 --eval-every 4000 --save-every 0 --densify-until 0 > /tmp/3dgs_gsplat.log 2>&1
echo "[gs] done 
/12/2026 19:12:33"
