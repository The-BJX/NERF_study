#!/bin/bash
# Overnight-safe queue: only work that finishes before 01:00 (the server is
# billed by the hour, so nothing should be left running past midnight).
#   1) polar render + diagnostics for the 3DGS sky model (finishing now)
#   2) NeRF classic ablations at 12k: white / sky / sky+prior
#   3) if time permits, NeRF classic sky+prior at 30k + its polar render
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"
echo "[nf] start $(date)"

while pgrep -f "gaussian_splatting.train" > /dev/null; do sleep 20; done
echo "[nf] 3DGS done $(date)"

# 1) 3DGS polar orbit (the 3DGS sky model just finished)
/root/miniconda3/bin/python -u -m scripts.render_polar --impl 3dgs \
  --ckpt runs/3dgs_gsplat_sky/ckpt_last.pt --data data/real_pos3b_sky \
  --out runs/3dgs_gsplat_sky/polar --frames 60 --elev-from 60 --elev-to 5 \
  --radius 0.28 --sky > /tmp/3dgs_polar.log 2>&1
echo "[nf] 3dgs polar: $(ls runs/3dgs_gsplat_sky/polar 2>/dev/null | wc -l) frames"

# 2) NeRF classic ablations at 12k
/root/miniconda3/bin/python -u -m nerf_classic.train --data data/real_pos3b \
  --out runs/nf_white --iters 12000 --eval-every 6000 --save-every 0 \
  --fg-ratio 0.5 > /tmp/nf_white.log 2>&1
grep -E '\[final\]' /tmp/nf_white.log

/root/miniconda3/bin/python -u -m nerf_classic.train --data data/real_pos3b_sky \
  --out runs/nf_sky --iters 12000 --eval-every 6000 --save-every 0 \
  --fg-ratio 0.5 --sky > /tmp/nf_sky.log 2>&1
grep -E '\[final\]' /tmp/nf_sky.log

/root/miniconda3/bin/python -u -m nerf_classic.train --data data/real_pos3b_sky \
  --out runs/nf_sky_prior --iters 12000 --eval-every 6000 --save-every 0 \
  --fg-ratio 0.5 --sky $CYL > /tmp/nf_sky_prior.log 2>&1
grep -E '\[final\]' /tmp/nf_sky_prior.log

# 3) only start the 30k run if it can finish comfortably before 01:00
H=$(date +%H%M)
echo "[nf] time now $H"
if [ "$H" -lt 2330 ]; then
  echo "[nf] starting 30k final run $(date)"
  /root/miniconda3/bin/python -u -m nerf_classic.train --data data/real_pos3b_sky \
    --out runs/nf_sky_prior30k --iters 30000 --eval-every 10000 --save-every 0 \
    --fg-ratio 0.5 --sky $CYL > /tmp/nf_sky_prior30k.log 2>&1
  grep -E '\[final\]' /tmp/nf_sky_prior30k.log
  /root/miniconda3/bin/python -u -m scripts.render_polar --ckpt runs/nf_sky_prior30k/ckpt_last.pt \
    --data data/real_pos3b_sky --out runs/nf_sky_prior30k/polar --frames 60 \
    --elev-from 60 --elev-to 5 --radius 0.28 --sky $CYL > /tmp/nf30k_polar.log 2>&1
  echo "[nf] nf30k polar: $(ls runs/nf_sky_prior30k/polar 2>/dev/null | wc -l) frames"
else
  echo "[nf] too late for the 30k run, skipping"
fi
echo "[nf] done $(date)"
