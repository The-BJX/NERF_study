#!/bin/bash
# Background-opacity diagnostic for each config of the OOD matrix.
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
for CFG in nosky_noprior nosky_prior sky_noprior sky_prior; do
  DATA=data/real_pos3b
  EXTRA=""
  case "$CFG" in sky_*) DATA=data/real_pos3b_sky;; esac
  case "$CFG" in *_prior) EXTRA="$CYL";; esac
  echo "=== $CFG"
  /root/miniconda3/bin/python -u diag_background.py --data "$DATA" \
    --ckpt "runs/m_$CFG/ckpt_last.pt" $EXTRA 2>&1 | grep '^\[bg\]'
done
