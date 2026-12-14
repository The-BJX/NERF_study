"""Geometric priors: a turntable cylinder that bounds the scene.

Density outside the cylinder is forced to zero (hard prior).  Mathematically
this is ``sigma_eff(x) = m(x) * sigma(x)`` with a fixed 0/1 indicator, so the
gradient is simply zeroed outside - sparse gradients, not broken gradients.  The
only non-differentiable set is the cylinder surface, which has measure zero.

World frame here is the checkerboard frame: the plate is z = 0, "up" is -Z
(that is the direction the board normal points), x/y are the board axes.
"""
from __future__ import annotations

import torch


class CylinderPrior:
    def __init__(self, centre_xy=(0.0283, 0.0304), radius=0.075,
                 z_lo=-0.20, z_hi=0.02, device=None):
        self.cx, self.cy = float(centre_xy[0]), float(centre_xy[1])
        self.r = float(radius)
        self.z_lo, self.z_hi = float(z_lo), float(z_hi)
        self.device = device

    # ------------------------------------------------------------------ queries
    def inside(self, pts: torch.Tensor) -> torch.Tensor:
        """(N,3) -> (N,1) float mask, 1 inside the cylinder."""
        dx = pts[:, 0:1] - self.cx
        dy = pts[:, 1:2] - self.cy
        r2 = dx * dx + dy * dy
        z = pts[:, 2:3]
        m = (r2 <= self.r * self.r) & (z >= self.z_lo) & (z <= self.z_hi)
        return m.to(pts.dtype)

    def mask_fn(self, pts: torch.Tensor) -> torch.Tensor:
        return self.inside(pts)

    # -------------------------------------------------------------------- clip
    def clip(self, o: torch.Tensor, d: torch.Tensor,
             t0: torch.Tensor, t1: torch.Tensor):
        """Intersect the ray intervals [t0, t1] with the cylinder.

        Rays that miss get a degenerate interval (t1 = t0), which renders as
        pure background because the mask zeroes sigma everywhere on them.
        """
        ox, oy, oz = o[:, 0] - self.cx, o[:, 1] - self.cy, o[:, 2]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]

        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - self.r * self.r
        disc = b * b - 4.0 * a * c

        eps = 1e-12
        parallel = a < eps
        inside_xy = c <= 0.0
        enters = torch.full_like(a, -float("inf"))
        exits = torch.full_like(a, float("inf"))
        # non-parallel rays
        hit = (~parallel) & (disc >= 0.0)
        if hit.any():
            sq = torch.sqrt(disc[hit])
            t_lo = (-b[hit] - sq) / (2.0 * a[hit])
            t_hi = (-b[hit] + sq) / (2.0 * a[hit])
            enters = enters.index_put((hit.nonzero(as_tuple=True)[0],), t_lo)
            exits = exits.index_put((hit.nonzero(as_tuple=True)[0],), t_hi)
        # parallel rays: inside the infinite cylinder or nothing
        ok_par = parallel & inside_xy
        # z slab
        zl = torch.full_like(a, -float("inf"))
        zh = torch.full_like(a, float("inf"))
        dz_ok = dz.abs() > eps
        if dz_ok.any():
            ta = (self.z_lo - oz[dz_ok]) / dz[dz_ok]
            tb = (self.z_hi - oz[dz_ok]) / dz[dz_ok]
            zl = zl.index_put((dz_ok.nonzero(as_tuple=True)[0],), torch.minimum(ta, tb))
            zh = zh.index_put((dz_ok.nonzero(as_tuple=True)[0],), torch.maximum(ta, tb))
        else:
            out_of_slab = (oz < self.z_lo) | (oz > self.z_hi)
            # handled below via 'valid'
            pass

        lo = torch.maximum(torch.maximum(t0, enters), zl)
        hi = torch.minimum(torch.minimum(t1, exits), zh)

        valid = hit | (ok_par & (dz.abs() > eps))
        if (~dz_ok).any():
            out_of_slab = (oz < self.z_lo) | (oz > self.z_hi)
            parallel_z = parallel & ~dz_ok & ~out_of_slab
            valid = valid | parallel_z
        lo = torch.where(valid, lo, t0)
        hi = torch.where(valid & (hi > lo), hi, lo)
        return lo, hi
