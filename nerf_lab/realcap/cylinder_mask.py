"""Cylinder-based foreground mask (the user's proposal).

For every pixel we shoot the ray and ask where it crosses the turntable cylinder
(radius 7 cm, axis = the fitted rotation axis):

  * the ray hits the top disc (|r| < R, on the plane)      -> keep
  * the ray crosses the cylinder wall *above* the plane    -> object: keep by green key
  * the ray crosses the wall *below* the plane, or misses  -> turntable side / table / background
                                                              -> drop

That removes the side of the plate and the wooden table exactly, without touching
the black squares or the figure's dark parts.
"""
from __future__ import annotations

import numpy as np


def cylinder_labels(shape, R, t, K, dist, axis, c, radius=0.07):
    """0 = drop, 1 = on the top disc, 2 = above the plane (object candidate)."""
    h, w = shape
    Kinv = np.linalg.inv(K)
    ys, xs = np.mgrid[0:h, 0:w, ].astype(np.float64)
    pix = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)], 1)
    d = pix @ Kinv.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    n = R[:, 2].copy()               # plane normal, oriented towards the camera
    if float((0.0 - t) @ n) < 0:
        n = -n
    plane_d = float(t @ n)           # plane: X.n = plane_d

    u = axis / np.linalg.norm(axis)
    cp = c - (c @ u) * u             # perpendicular part of the axis point
    a = d - (d @ u)[:, None] * u[None, :]           # perpendicular ray part
    a2 = (a * a).sum(1)
    ac = a @ cp
    cc = float(cp @ cp) - radius ** 2
    disc = ac ** 2 - a2 * cc
    s = np.full(len(d), -1.0)
    good = (a2 > 1e-12) & (disc >= 0)
    sq = np.sqrt(np.maximum(disc, 0.0))
    s1 = (ac[good] - sq[good]) / a2[good]
    s2 = (ac[good] + sq[good]) / a2[good]
    # nearer positive crossing of the (infinite) cylinder wall
    cand = np.where(s1 > 1e-6, s1, s2)
    s[good] = np.where(cand > 1e-6, cand, -1.0)

    lab = np.zeros(len(d), np.uint8)
    # 1) on the top disc: ray crosses the plane inside the rim
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        sp = (plane_d - 0.0) / denom
    hit = np.isfinite(sp) & (sp > 1e-6)
    P = sp[hit, None] * d[hit]
    r = np.linalg.norm(P - (P @ u)[:, None] * u[None, :] - cp[None, :], axis=1)
    on_disc = np.zeros(len(d), bool)
    on_disc[hit] = r < radius
    lab[on_disc] = 1

    # 2) ray crosses the cylinder wall above the plane
    above = np.zeros(len(d), bool)
    sel = (s > 0) & ~on_disc
    if sel.any():
        X = s[sel, None] * d[sel]
        hgt = (X - t) @ n
        above[sel] = hgt > 0.0
    lab[above] = 2
    return lab.reshape(h, w), s.reshape(h, w)
