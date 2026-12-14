#!/usr/bin/env bash
# Fast end-to-end check: unit tests, dataset validation, then 100-300 iteration
# smoke runs of all three implementations (a few minutes on a GPU, ~10 on CPU).
#
#   bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== unit tests"
python -m pytest tests -q 2>/dev/null || python -m tests.test_core

echo "== dataset validation"
python -m dataset_tools.verify_dataset --data data/sword --n-frames 4

echo "== smoke: vanilla NeRF"
python -m nerf_classic.train --smoke --data data/sword --out runs/_smoke/nerf

echo "== smoke: Instant-NGP"
python -m instant_ngp.train --smoke --data data/sword --out runs/_smoke/ngp

echo "== smoke: 3DGS"
python -m gaussian_splatting.train --smoke --data data/sword --out runs/_smoke/3dgs

echo "all good"
