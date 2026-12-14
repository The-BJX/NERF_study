#!/bin/bash
# After the running NeRF baseline + prior run finishes, train NGP + cylinder
# prior on the re-framed dataset (pos3b: 576px, 21 cm of vertical coverage so
# the 15 cm object and the empty space above it are both visible).
cd /root/nerf_lab || exit 1
while pgrep -f "nerf_classic.train" > /dev/null; do
  sleep 30
done
echo "[queue] nerf done, starting ngp_pos3b_cyl at $(date)"
/root/miniconda3/bin/python -u -m instant_ngp.train --data data/real_pos3b \
  --out runs/ngp_pos3b_cyl --iters 30000 --eval-every 4000 --save-every 0 --fg-ratio 0 \
  --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01 \
  > /tmp/ngp_pos3b_cyl.log 2>&1
echo "[queue] finished at $(date)"
