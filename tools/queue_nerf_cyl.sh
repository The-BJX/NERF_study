#!/bin/bash
# Queue the classic NeRF (with the cylinder prior) after ngp_p3_cyl finishes.
cd /root/nerf_lab || exit 1
while pgrep -f "instant_ngp.train" > /dev/null; do
  sleep 30
done
echo "[queue] ngp_p3_cyl done, starting nerf_p3_cyl at $(date)"
/root/miniconda3/bin/python -u -m nerf_classic.train --data data/real_pos3 \
  --out runs/nerf_p3_cyl --iters 30000 --eval-every 4000 --save-every 0 \
  --fg-ratio 0.5 --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.20 0.02 \
  > /tmp/nerf_p3_cyl.log 2>&1
echo "[queue] finished at $(date)"
