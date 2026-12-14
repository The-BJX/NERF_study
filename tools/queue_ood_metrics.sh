#!/bin/bash
# Run the OOD metric suite for every model in the study, after the night queue.
export PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin
export CUDA_HOME=/usr/local/cuda
cd /root/nerf_lab || exit 1
while pgrep -f "queue_nerf.sh" > /dev/null || pgrep -f "nerf_classic.train" > /dev/null \
      || pgrep -f "gaussian_splatting.train" > /dev/null; do sleep 30; done
echo "[oodq] start $(date)"
PY=/root/miniconda3/bin/python
CYL="--cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.12 0.01"

$PY -u ood_metrics.py --data data/real_pos3b --ckpt runs/m_nosky_noprior/ckpt_last.pt --frames 12 --tag 12k_white --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b --ckpt runs/m_nosky_prior/ckpt_last.pt --frames 12 --prior $CYL --tag 12k_white_prior --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/m_sky_noprior/ckpt_last.pt --sky --frames 12 --tag 12k_sky --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/m_sky_prior/ckpt_last.pt --sky --frames 12 --prior $CYL --tag 12k_sky_prior --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/lam0.003_white/ckpt_last.pt --frames 12 --tag 12k_white_al003 --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/lam0.003_sky/ckpt_last.pt --sky --frames 12 --tag 12k_sky_al003 --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/long_sky_prior/ckpt_last.pt --sky --frames 12 --prior $CYL --tag 60k_sky_prior --out runs/oodmetrics
$PY -u ood_metrics.py --data data/real_pos3b_sky --ckpt runs/3dgs_gsplat_sky/ckpt_last.pt --impl 3dgs --sky --frames 12 --tag 3dgs_sky --out runs/oodmetrics
for f in nf_white nf_sky nf_sky_prior nf_sky_prior30k; do
  if [ -f "runs/$f/ckpt_last.pt" ]; then
    EXTRA=""
    case "$f" in *white) DATA=data/real_pos3b;; *) DATA=data/real_pos3b_sky; EXTRA="--sky";; esac
    case "$f" in *prior*) EXTRA="$EXTRA $CYL --prior";; esac
    $PY -u ood_metrics.py --data "$DATA" --ckpt "runs/$f/ckpt_last.pt" --impl nerf --frames 12 --tag "$f" $EXTRA --out runs/oodmetrics
  fi
done
echo "[oodq] done $(date)"
