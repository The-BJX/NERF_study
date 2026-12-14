"""Analytic textured sky.

Why: with a *constant* white background a NeRF can explain a background ray by
either (a) zero density everywhere, or (b) a white surface at some depth.  The
loss cannot tell them apart, so floaters survive — that is exactly the fog we see
when rendering from elevations the training views never covered.

A **textured** sky breaks that degeneracy: a ray that hits any density sees its
colour blended with the sky, and only a perfectly transparent ray reproduces the
texture.  This is the standard "known environment map" prior, but analytic so
that novel views can be rendered at any pose.

The texture is a deterministic sum of sines over the direction vector - smooth
enough to be reconstructed, structured enough that a fake surface cannot match
it.  Both the dataset synthesis and the renderer call this same function.
"""
from __future__ import annotations

import numpy as np
import torch

# fixed coefficients: (kx, ky, kz, phase)
_WAVES = (
    (3.1, -1.7, 2.3, 0.11),
    (-2.3, 4.1, 1.3, 1.37),
    (1.9, 2.7, -3.3, 2.71),
    (6.3, -5.1, 4.9, 0.63),
    (-7.7, 6.3, 8.1, 1.91),
    (11.3, -9.7, 12.1, 0.37),
    (-13.7, 15.1, -11.3, 2.29),
)


def sky_color(dirs: torch.Tensor) -> torch.Tensor:
    """dirs (N,3) unit vectors -> (N,3) colours in [0,1]."""
    d = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    out = []
    for ch in range(3):
        acc = torch.zeros(len(d), device=d.device, dtype=d.dtype)
        for i, (kx, ky, kz, ph) in enumerate(_WAVES):
            w = torch.tensor([kx, ky, kz], device=d.device, dtype=d.dtype)
            # rotate each channel's wave a little so the three channels differ
            w = torch.stack([w[(0 + ch) % 3], w[(1 + ch) % 3], w[(2 + ch) % 3]])
            acc = acc + torch.sin(d @ w + ph + 0.7 * ch)
        out.append(0.5 + 0.42 * acc / len(_WAVES))
    return torch.stack(out, -1).clamp(0.0, 1.0)


def sky_color_np(dirs: np.ndarray) -> np.ndarray:
    """numpy version (dataset synthesis)."""
    t = torch.as_tensor(dirs, dtype=torch.float32)
    return sky_color(t.reshape(-1, 3)).reshape(*dirs.shape[:-1], 3).numpy()


def sky_image(height: int, width: int, c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Sky seen through a camera: (H,W,3) float image."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)
    dirs_cam = np.linalg.inv(K) @ pix                       # (3,N)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=0, keepdims=True)
    R = c2w[:3, :3]
    dirs_world = (R @ dirs_cam).T.reshape(height, width, 3)
    return sky_color_np(dirs_world)
