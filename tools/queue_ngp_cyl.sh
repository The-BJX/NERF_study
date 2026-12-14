#!/bin/bash
# Queue the cylinder-prior NGP run after the 3DGS baseline finishes.
cd /root/nerf_lab || exit 1
while pgrep -f "gaussian_splatting.train" > /dev/null; do
  sleep 30
done
echo "[queue] 3DGS done, starting ngp_p3_cyl at $(date)"
/root/miniconda3/bin/python -u -m instant_ngp.train --data data/real_pos3 \
  --out runs/ngp_p3_cyl --iters 30000 --eval-every 4000 --save-every 0 --fg-ratio 0 \
  --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.20 0.02 \
  > /tmp/ngp_p3_cyl.log 2>&1
echo "[queue] finished at $(date)"
