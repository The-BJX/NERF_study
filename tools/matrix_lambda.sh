#!/bin/bash
# lambda sweep for the background-opacity loss (0.1 was far too strong: it
# crushed foreground opacity to 0.64 and cost 3-7 dB).
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
echo "[lam] start $(date)"
for LAM in 0.01 0.003; do
  for CFG in white sky; do
    if [ "$CFG" = "white" ]; then DATA=data/real_pos3b; EXTRA=""; else DATA=data/real_pos3b_sky; EXTRA="--sky"; fi
    NAME="lam${LAM}_$CFG"
    echo "=== $NAME $(date)"
    /root/miniconda3/bin/python -u -m instant_ngp.train --data "$DATA" --out "runs/$NAME" \
      --iters 12000 --eval-every 6000 --save-every 0 --fg-ratio 0 \
      --lambda-alpha "$LAM" $EXTRA > "/tmp/$NAME.log" 2>&1
    grep -E '\[final\]' "/tmp/$NAME.log"
    /root/miniconda3/bin/python -u diag_background.py --data "$DATA" \
      --ckpt "runs/$NAME/ckpt_last.pt" --max-views 20 --chunk 4096 $EXTRA 2>&1 | grep '^\[bg\]'
  done
done
echo "[lam] done $(date)"
