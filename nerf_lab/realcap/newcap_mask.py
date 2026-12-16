"""Mask builder for the two-camera ``new_data.mp4`` capture (2026-12).

Differences from the older ``build_pos3_dataset.build_mask`` that were needed
because the new capture is closer / the green screen is brighter:

* the top disc radius is the *measured* turntable radius (diameter 14 cm ->
  7.0 cm), not the 7.5 cm safety margin used before.  The 7.5 cm disc included
  a 5 mm ring of green-screen background around the plate.
* green pixels on the top disc are removed only when they are *bright screen
  green* (G > 80 and G > R + 20 and G > B + 20).  The dark, green-cast pixels on
  the black plate are reflections and must be kept - running the full green key
  on the plate punches large holes in it.
* no morphological closing / hole filling: closing was what filled the small
  see-through windows and sharp green wedges between hair strands and limbs.
  We only remove isolated speckle with a 3x3 opening and keep the largest
  connected component.
"""
from __future__ import annotations

import cv2
import numpy as np

from realcap.build_pos3_dataset import green_mask
from realcap.cylinder_mask import cylinder_labels


def bright_screen_green(bgr: np.ndarray) -> np.ndarray:
    """Bright saturated green of the screen; does NOT fire on dark plate reflections."""
    b = bgr[..., 0].astype(np.int32)
    g = bgr[..., 1].astype(np.int32)
    r = bgr[..., 2].astype(np.int32)
    return (g > 80) & (g > r + 20) & (g > b + 20)


def build_mask_v2(bgr: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray,
                  dist: np.ndarray, axis: np.ndarray, c: np.ndarray,
                  radius: float = 0.07, plate_radius: float | None = None):
    """Return (keep, info).  Frame-independent of the turntable phase.

    R,t only need to describe the (fixed) plate plane orientation/position;
    the calibration reference pose is enough for every frame.
    """
    h, w = bgr.shape[:2]
    cyl, _ = cylinder_labels((h, w), R, t, K, dist, axis, c, radius=radius)
    g = green_mask(bgr)
    bright = bright_screen_green(bgr)

    # top disc: drop only bright screen green (boundary / see-through gaps)
    # above-plane: drop everything the green key calls green (incl. dark spill)
    cand = (((cyl == 1) & ~bright) | ((cyl == 2) & ~g)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    if n <= 1:
        return np.zeros((h, w), bool), dict(cyl=cyl, green=g, bright=bright)
    biggest = 1 + int(np.argmax(stats[1:, 4]))
    keep = (lab == biggest)
    info = dict(cyl=cyl, green=g, bright=bright)
    return keep, info
