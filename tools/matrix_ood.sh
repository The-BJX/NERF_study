#!/bin/bash
# Comparison matrix for out-of-distribution (polar) generalisation.
#   4 configs x 12k NGP steps, then a polar-orbit render for each:
#     nosky_noprior  : flat white background, no cylinder prior  (original baseline)
#     nosky_prior    : flat white + 12 cm cylinder prior
#     sky_noprior    : textured analytic sky, no prior
#     sky_prior      : textured sky + 12 cm cylinder prior       (both ideas)
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
echo "[matrix] start $(date)"
for CFG in nosky_noprior nosky_prior sky_noprior sky_prior; do
  DATA=data/real_pos3b
  EXTRA=""
  case "$CFG" in sky_*) DATA=data/real_pos3b_sky; EXTRA="$EXTRA --sky";; esac
  case "$CFG" in *_prior) EXTRA="$EXTRA $CYL";; esac
  echo "=== $CFG  data=$DATA  extra=$EXTRA  $(date)"
  /root/miniconda3/bin/python -u -m instant_ngp.train --data "$DATA" --out "runs/m_$CFG" \
    --iters 12000 --eval-every 4000 --save-every 0 --fg-ratio 0 $EXTRA \
    > "/tmp/m_$CFG.log" 2>&1
  tail -2 "/tmp/m_$CFG.log"
  /root/miniconda3/bin/python -u -m scripts.render_polar \
    --ckpt "runs/m_$CFG/ckpt_last.pt" --data "$DATA" --out "runs/m_$CFG/polar" \
    --frames 60 --elev-from 60 --elev-to 5 --radius 0.28 $EXTRA \
    > "/tmp/m_${CFG}_polar.log" 2>&1
  echo "--- polar done: $(ls runs/m_$CFG/polar 2>/dev/null | wc -l) frames"
done
echo "[matrix] done $(date)"
