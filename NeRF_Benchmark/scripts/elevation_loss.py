"""Training-only vertical weighting for single-elevation training splits."""

import math
from pathlib import Path


# +1 emphasizes the top of the image. Image row zero is at the top.
# Direction comes from the training protocol, never from a held-out image.
TRAIN_DIRECTION = {"newcap_v1": 1, "newcap_v2": -1, "lego_high": 1}


def validate(args, parser):
    strength = args.row_bias
    if not math.isfinite(strength) or abs(strength) >= 1:
        parser.error("--row-bias must be finite and strictly between -1 and 1")
    if not strength:
        # Preserve the exact configuration of older checkpoints.
        del args.row_bias
    elif args.split not in TRAIN_DIRECTION:
        parser.error("--row-bias requires newcap_v1, newcap_v2 or lego_high")


def output(args, run_id, directory):
    if not hasattr(args, "row_bias"):
        return run_id, directory
    return f"{run_id}-row-v1-{args.row_bias}", Path("experiments/row_bias/metrics")


def row_weights(rows, height, slope):
    """Return positive, unit-mean weights over the actual pixels or sampled rays."""
    if height < 1 or not abs(slope) < 1:
        raise ValueError("Expected positive height and |slope| < 1")
    # Normalize pixel centers, keeping the same profile at any image size.
    vertical = 1.0 - (2.0 * rows.float() + 1.0) / height
    weights = 1.0 + slope * vertical
    return weights / weights.mean()


def training_weights(args, rows, height):
    return row_weights(rows, height, TRAIN_DIRECTION[args.split] * args.row_bias)
