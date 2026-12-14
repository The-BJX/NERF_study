#!/usr/bin/env bash
# Regression suite on the server: unit tests + dataset check + 3 smoke runs.
# Writes /tmp/smoke_all.log and ends with ALL_OK (or a Traceback).
set -u
cd /root/nerf_lab
PY=${NERF_PY:-/root/miniconda3/bin/python}
export PYTHONUNBUFFERED=1
{
  echo "=== unit tests"
  $PY -m tests.test_core
  echo "=== dataset verify"
  $PY -m dataset_tools.verify_dataset --data data/sword --n-frames 2
  echo "=== smoke nerf"
  $PY -m nerf_classic.train --smoke --out /tmp/s_nerf
  echo "=== smoke ngp"
  $PY -m instant_ngp.train --smoke --out /tmp/s_ngp
  echo "=== smoke 3dgs"
  $PY -m gaussian_splatting.train --smoke --out /tmp/s_gs
  echo ALL_OK
} > /tmp/smoke_all.log 2>&1
