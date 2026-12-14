#!/bin/bash
# Repair the user-space NVIDIA driver libraries after the accidental
# nvidia-cuda-toolkit install bumped them to 580.196 while the host kernel
# module is 580.105 (NVML version mismatch -> no CUDA).
set -e
LIB=/usr/lib/x86_64-linux-gnu
for base in libcuda.so.1 libnvidia-ml.so.1 libcudadebugger.so.1; do
  target=$(readlink -f "$LIB/$base")
  echo "$base currently -> $(basename "$target")"
done
ln -sf "$LIB/libcuda.so.580.105.08" "$LIB/libcuda.so.1"
ln -sf "$LIB/libnvidia-ml.so.580.105.08" "$LIB/libnvidia-ml.so.1"
ln -sf "$LIB/libcudadebugger.so.580.105.08" "$LIB/libcudadebugger.so.1"
ldconfig || true
echo "--- after:"
for base in libcuda.so.1 libnvidia-ml.so.1 libcudadebugger.so.1; do
  echo "$base -> $(basename "$(readlink -f "$LIB/$base")")"
done
echo "--- nvidia-smi:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "--- torch:"
/root/miniconda3/bin/python -c "import torch; print('cuda', torch.cuda.is_available())" 2>&1 | tail -1
