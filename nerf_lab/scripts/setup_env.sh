#!/usr/bin/env bash
# Create an environment for the three implementations.
#
#   bash scripts/setup_env.sh            # uses the CUDA 12.8 wheels
#   TORCH_INDEX=cu130 bash scripts/setup_env.sh
#
# CUDA 12.8 wheels run fine on a CUDA 13 driver (driver minor versions are
# backward compatible); use cu130 only if that wheel index exists for your
# Python version.  No CUDA toolkit / nvcc is required by any of the three
# implementations - none of them compiles a custom kernel.
set -euo pipefail

TORCH_INDEX=${TORCH_INDEX:-cu128}
PY=${PY:-python}

$PY -m pip install --upgrade pip
$PY -m pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}"
$PY -m pip install -r requirements.txt

$PY - <<'PYCHECK'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          "sm", ".".join(map(str, torch.cuda.get_device_capability(0))))
    print("vram", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
PYCHECK
