"""gsplat backend: drop-in replacement for the hand-written rasteriser.

Same signature/return shape as ``gaussian_splatting.rasterizer.render_gaussians``
so the trainer can switch with ``--backend gsplat``.  Precomputed RGB is passed
(``sh_degree=None``) because the model already evaluates its SH coefficients per
Gaussian; gradients still flow back into ``model.sh``.

``sky`` (optional) composites the analytic textured background instead of a flat
colour, matching the NeRF variants so the comparison is like-for-like.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _ray_dirs(c2w, K, height, width, device):
    """(H,W,3) unit ray directions in world coordinates (OpenCV camera)."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)
    dirs_cam = np.linalg.inv(K.detach().cpu().numpy()) @ pix
    dirs_cam /= np.linalg.norm(dirs_cam, axis=0, keepdims=True)
    R = c2w[:3, :3].detach().cpu().numpy()
    return torch.tensor((R @ dirs_cam).T.reshape(height, width, 3),
                        device=device, dtype=torch.float32)


def render_gaussians_gsplat(model, c2w, K, height, width, bg=(1.0, 1.0, 1.0),
                            near: float = 0.05, return_aux: bool = False,
                            sky=None, **_ignored):
    """Render one frame with gsplat's CUDA rasteriser (OpenCV camera)."""
    from gsplat import rasterization

    if not torch.is_tensor(c2w):
        c2w = torch.as_tensor(c2w, device=model.xyz.device, dtype=torch.float32)
    if not torch.is_tensor(K):
        K = torch.as_tensor(K, device=model.xyz.device, dtype=torch.float32)

    R = c2w[:3, :3]
    w2c = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    w2c[:3, :3] = R.transpose(0, 1)
    w2c[:3, 3] = -R.transpose(0, 1) @ c2w[:3, 3]

    means = model.xyz
    quats = F.normalize(model.quat, dim=-1)
    scales = model.scaling()
    opac = model.opacity_val().reshape(-1)
    colors = model.colors(c2w[:3, 3])

    img, alpha, meta = rasterization(
        means, quats, scales, opac, colors,
        w2c[None], K[None], int(width), int(height),
        sh_degree=None, near_plane=near, far_plane=1e10,
    )
    if sky is not None:
        dirs = _ray_dirs(c2w, K, int(height), int(width), img.device)
        bg_t = sky(dirs.reshape(-1, 3)).reshape(int(height), int(width), 3)
    else:
        bg_t = torch.as_tensor(bg, device=img.device, dtype=img.dtype).reshape(1, 1, 3)
    rgb = img[0] + (1.0 - alpha[0]) * bg_t
    proj = {"means2d": meta["means2d"]}
    return (rgb, alpha[0], proj) if return_aux else (rgb, alpha[0])
