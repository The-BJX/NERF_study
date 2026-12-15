#!/bin/bash
# Finish the two jobs that failed overnight (both were argument/backend bugs).
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
echo "[fix] start $(date)"

# 3DGS OOD metrics (the overnight run used the native rasteriser by mistake)
/root/miniconda3/bin/python -u ood_metrics.py --data data/real_pos3b_sky \
  --ckpt runs/3dgs_gsplat_sky/ckpt_last.pt --impl 3dgs --sky --frames 12 \
  --tag 3dgs_sky --out runs/oodmetrics 2>&1 | grep '^\[ood\]'

# NeRF 30k polar (overnight used the default --impl ngp)
/root/miniconda3/bin/python -u -m scripts.render_polar --impl nerf \
  --ckpt runs/nf_sky_prior30k/ckpt_last.pt --data data/real_pos3b_sky \
  --out runs/nf_sky_prior30k/polar --frames 60 --elev-from 60 --elev-to 5 \
  --radius 0.28 --sky $CYL > /tmp/nf30k_polar.log 2>&1
echo "[fix] nf30k polar: $(ls runs/nf_sky_prior30k/polar 2>/dev/null | wc -l) frames"
echo "[fix] done $(date)"
