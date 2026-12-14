#!/usr/bin/env bash
# Train all three implementations on the sword dataset, one after another.
#
#   bash scripts/train_all.sh                 # full schedules (~3-4 h on a 4090)
#   QUICK=1 bash scripts/train_all.sh         # 3k iterations each (~15 min)
#
set -euo pipefail

DATA=${DATA:-data/sword}
OUT=${OUT:-runs}
QUICK=${QUICK:-0}

if [ "$QUICK" = "1" ]; then
  NERF_ITERS=3000; NGP_ITERS=3000; GS_ITERS=3000; DS=2
else
  NERF_ITERS=60000; NGP_ITERS=25000; GS_ITERS=30000; DS=1
fi

echo "== 1/3 vanilla NeRF ($NERF_ITERS iters, 256px-$DS)"
python -m nerf_classic.train --data "$DATA" --out "$OUT/nerf_classic" \
    --downscale "$DS" --iters "$NERF_ITERS" --eval-every 10000 --save-every 20000

echo "== 2/3 Instant-NGP ($NGP_ITERS iters)"
python -m instant_ngp.train --data "$DATA" --out "$OUT/instant_ngp" \
    --downscale "$DS" --iters "$NGP_ITERS" --eval-every 5000 --save-every 10000

echo "== 3/3 3D Gaussian Splatting ($GS_ITERS iters)"
python -m gaussian_splatting.train --data "$DATA" --out "$OUT/3dgs" \
    --downscale "$DS" --iters "$GS_ITERS" --eval-every 5000 --save-every 10000

echo
echo "done.  metrics:"
for d in nerf_classic instant_ngp 3dgs; do
  echo "--- $OUT/$d"
  tail -n 3 "$OUT/$d/metrics.json" 2>/dev/null || true
done
