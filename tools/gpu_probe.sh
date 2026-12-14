#!/bin/bash
# Probe whether gsplat can be used on this box (no system nvcc).
set -x
/root/miniconda3/bin/pip install -q gsplat 2>&1 | tail -2
cd /tmp || exit 1
CUDA_HOME=/root/miniconda3 TORCH_CUDA_ARCH_LIST=8.9 \
  timeout 600 /root/miniconda3/bin/python - <<'PY'
import torch
try:
    import gsplat
    print("gsplat", gsplat.__version__)
except Exception as e:
    print("IMPORT FAIL", type(e).__name__, e)
    raise SystemExit
# try a tiny rasterisation to force the JIT compile
try:
    from gsplat import rasterization
    import torch
    N = 16
    means = torch.randn(N, 3, device="cuda") * 0.1
    quats = torch.zeros(N, 4, device="cuda"); quats[:, 0] = 1.0
    scales = torch.full((N, 3), 0.02, device="cuda")
    opac = torch.rand(N, device="cuda")
    cols = torch.rand(N, 3, device="cuda")
    vm = torch.eye(4, device="cuda")[None].repeat(1, 1, 1)
    vm[0, 2, 3] = 0.3
    K = torch.tensor([[[800.0, 0, 256], [0, 800.0, 256], [0, 0, 1]]], device="cuda")
    out, alpha, info = rasterization(means, quats, scales, opac, cols, vm, K, 512, 512)
    print("RASTER OK", out.shape, float(out.mean()))
except Exception as e:
    print("RASTER FAIL", type(e).__name__, str(e)[:400])
PY
