#!/bin/bash
# Step 2: move the bumped 580.196 user-space libraries out of the loader path so
# ldconfig can only pick the 580.105 ones that match the host kernel module.
LIB=/usr/lib/x86_64-linux-gnu
BAK=/root/nvidia_libs_580196
mkdir -p "$BAK"
for f in libcuda.so.580.196.07 libnvidia-ml.so.580.196.07 \
         libcudadebugger.so.580.196.07; do
  if [ -e "$LIB/$f" ]; then mv "$LIB/$f" "$BAK/"; echo "moved $f"; fi
done
ldconfig
echo "--- after ldconfig:"
for base in libcuda.so.1 libnvidia-ml.so.1 libcudadebugger.so.1; do
  echo "$base -> $(basename "$(readlink -f "$LIB/$base")")"
done
echo "--- nvidia-smi:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -2
echo "--- torch:"
/root/miniconda3/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | tail -1
