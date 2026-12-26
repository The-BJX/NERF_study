"""One reproducible RGB triple per update, independent of model and ray RNGs."""

import random
from pathlib import Path


def color(seed, step):
    rng = random.Random(f"batch-rgb-v1:{seed}:{step}")
    return [rng.random() for _ in range(3)]


def foreground(white, alpha):
    # Processed RGB is already composited on white. Recover premultiplied
    # foreground, bounding Lanczos ringing and 8-bit quantization at edges.
    return (white - (1 - alpha)).clamp_min(0).minimum(alpha)


def compose(white, mask, bg):
    alpha = mask.unsqueeze(-1)
    return foreground(white, alpha) + (1 - alpha) * bg


def configure(args, run_id):
    if args.random_bg:
        return run_id + "-randbg", Path("experiments/random_bg/metrics")
    # Keep old config dictionaries identical for white checkpoint resume.
    del args.random_bg
    return run_id, Path("results/metrics")
