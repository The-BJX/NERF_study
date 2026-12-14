#!/bin/bash
# Complete the 2x2: does a background-opacity loss make the textured sky redundant?
# Waits for the running 60k job, then runs three 12k configs and their diagnostics.
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
while pgrep -f "instant_ngp.train" > /dev/null; do sleep 30; done
echo "[alpha] long run finished, starting the alpha-loss matrix $(date)"

run_one () {
  CFG=$1; DATA=$2; shift 2
  echo "=== $CFG  data=$DATA  $*  $(date)"
  /root/miniconda3/bin/python -u -m instant_ngp.train --data "$DATA" --out "runs/a_$CFG" \
    --iters 12000 --eval-every 6000 --save-every 0 --fg-ratio 0 --lambda-alpha 0.1 "$@" \
    > "/tmp/a_$CFG.log" 2>&1
  tail -1 "/tmp/a_$CFG.log"
  /root/miniconda3/bin/python -u diag_background.py --data "$DATA" \
    --ckpt "runs/a_$CFG/ckpt_last.pt" --max-views 20 --chunk 4096 "$@" 2>&1 | grep '^\[bg\]'
  /root/miniconda3/bin/python -u -m scripts.render_polar --ckpt "runs/a_$CFG/ckpt_last.pt" \
    --data "$DATA" --out "runs/a_$CFG/polar" --frames 60 --elev-from 60 --elev-to 5 \
    --radius 0.28 "$@" > "/tmp/a_${CFG}_polar.log" 2>&1
  echo "--- polar: $(ls runs/a_$CFG/polar 2>/dev/null | wc -l) frames"
}

# 1) flat white + alpha loss (no sky, no prior)  -> answers "was the sky a detour?"
run_one white_aloss data/real_pos3b
# 2) textured sky + alpha loss (no prior)
run_one sky_aloss data/real_pos3b_sky --sky
# 3) everything: sky + prior + alpha loss
run_one sky_prior_aloss data/real_pos3b_sky --sky $CYL
echo "[alpha] done $(date)"
