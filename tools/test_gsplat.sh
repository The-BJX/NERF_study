#!/bin/bash
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
cd /root || exit 1
/root/miniconda3/bin/python - <<'PY'
import os, shutil, torch
print("which ninja:", shutil.which("ninja"))
print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available())
from gsplat import rasterization
N = 64
means = torch.randn(N, 3, device="cuda") * 0.05
quats = torch.zeros(N, 4, device="cuda"); quats[:, 0] = 1.0
scales = torch.full((N, 3), 0.02, device="cuda")
opac = torch.rand(N, device="cuda")
cols = torch.rand(N, 3, device="cuda")
vm = torch.eye(4, device="cuda")[None]
vm[0, 2, 3] = 0.3
K = torch.tensor([[[800.0, 0, 288], [0, 800.0, 333], [0, 0, 1]]], device="cuda")
out, alpha, meta = rasterization(means, quats, scales, opac, cols, vm, K, 576, 667, sh_degree=None)
print("RASTER OK", tuple(out.shape), tuple(alpha.shape), float(out.mean()))
PY
