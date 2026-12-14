#!/bin/bash
# Restart the chain cleanly: kill stragglers, render the turntable, then run the
# 60k cylinder-prior training.  Launched with setsid so a local disconnect does
# not interrupt it.
pkill -9 -f render_turntable 2>/dev/null
pkill -9 -f instant_ngp.train 2>/dev/null
sleep 3
cd /root/nerf_lab || exit 1
echo "[chain] start $(date)"
rm -rf runs/ngp_pos3b_cyl/turntable
/root/miniconda3/bin/python -u -m scripts.render_turntable \
  --ckpt runs/ngp_pos3b_cyl/ckpt_last.pt --data data/real_pos3b \
  --motion data/pos3_motion.json --out runs/ngp_pos3b_cyl/turntable --frames 120 \
  --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01 \
  > /tmp/tt_final.log 2>&1
echo "[chain] turntable done $(date)"
/root/miniconda3/bin/python -u -m instant_ngp.train --data data/real_pos3b \
  --out runs/ngp_pos3b_cyl60k --iters 60000 --eval-every 10000 --save-every 0 \
  --fg-ratio 0 --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01 \
  > /tmp/ngp60k_final.log 2>&1
echo "[chain] training done $(date)"
