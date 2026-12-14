#!/bin/bash
# Close the loop:
#  1) polar renders for the two lambda=0.003 models (does the alpha loss fix the
#     *interior* fog that the sky+prior 60k model showed?)
#  2) sky + prior + alpha loss 0.003  (the "everything" combination)
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
echo "[cl] start $(date)"

render_polar () {
  NAME=$1; DATA=$2; shift 2
  /root/miniconda3/bin/python -u -m scripts.render_polar --ckpt "runs/$NAME/ckpt_last.pt" \
    --data "$DATA" --out "runs/$NAME/polar" --frames 60 --elev-from 60 --elev-to 5 \
    --radius 0.28 "$@" > "/tmp/${NAME}_polar.log" 2>&1
  echo "--- $NAME polar: $(ls runs/$NAME/polar 2>/dev/null | wc -l) frames"
}

render_polar lam0.003_white data/real_pos3b
render_polar lam0.003_sky   data/real_pos3b_sky --sky

echo "=== sky_prior_al0.003 $(date)"
/root/miniconda3/bin/python -u -m instant_ngp.train --data data/real_pos3b_sky \
  --out runs/sky_prior_al003 --iters 12000 --eval-every 6000 --save-every 0 --fg-ratio 0 \
  --sky --lambda-alpha 0.003 $CYL > /tmp/sky_prior_al003.log 2>&1
grep -E '\[final\]' /tmp/sky_prior_al003.log
/root/miniconda3/bin/python -u diag_background.py --data data/real_pos3b_sky \
  --ckpt runs/sky_prior_al003/ckpt_last.pt --max-views 20 --chunk 4096 --sky $CYL 2>&1 | grep '^\[bg\]'
render_polar sky_prior_al003 data/real_pos3b_sky --sky $CYL
echo "[cl] done $(date)"
