#!/usr/bin/env bash
# Print progress of the three server runs.
cd /root/nerf_lab || exit 1
for r in ngp 3dgs nerf; do
  echo "=== $r"
  test -f "runs/$r/train.log" && tail -n 2 "runs/$r/train.log"
  test -f "runs/$r/metrics.json" && grep -E 'psnr' "runs/$r/metrics.json" | tail -n 2
  test -f "runs/$r/DONE" && echo "[DONE]"
done
echo "=== gpu"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
ls runs/*/DONE 2>/dev/null | wc -l
