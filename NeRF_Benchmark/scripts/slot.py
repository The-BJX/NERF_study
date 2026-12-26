# Acquire before importing CUDA to serialize training and video jobs on Windows.
import time
import msvcrt
from pathlib import Path


def acquire():
    Path("experiments").mkdir(exist_ok=True)
    f = open("experiments/gpu.lock", "a+")
    while True:
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return f
        except OSError:
            time.sleep(0.25)
