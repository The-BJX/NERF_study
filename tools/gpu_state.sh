#!/bin/bash
echo "== torch cuda:"
/root/miniconda3/bin/python -c "import torch; print(torch.cuda.is_available())" 2>&1 | tail -2
echo "== driver:"
cat /proc/driver/nvidia/version 2>/dev/null | head -1
echo "== nvml:"
ls -la /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* 2>/dev/null | head -3
echo "== apt toolkit installed:"
dpkg -l 2>/dev/null | grep -c nvidia-cuda-toolkit
echo "== nvidia-smi:"
nvidia-smi 2>&1 | head -4
