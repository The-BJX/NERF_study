"""A differentiable 3D Gaussian Splatting rasteriser written in pure PyTorch.

The reference 3DGS rasteriser is a hand-written CUDA kernel.  This file
implements the same algorithm with big tensor ops so that it runs on *any*
PyTorch install (CPU included, no nvcc):

  1. project each 3D Gaussian to a 2D ellipse (EWA splatting),
  2. bin the splats into 16x16 tiles (counting sort, padded to K per tile),
  3. per tile: evaluate alpha = o * exp(-0.5 d^T Σ⁻¹ d) for all pixels,
     depth-sort the splats, and composite front-to-back.

It is ~5-15x slower than the CUDA kernel but produces the same image up to
sorting/edge-order differences, and it is unit-tested against a brute-force
per-pixel reference (see ``tests/test_rasterizer.py``).
"""

from __future__ import annotations

import math

import torch

from .gaussian import quat_to_rotmat


# ----------------------------------------------------------------- projection
def project_gaussians(means, scales, quats, w2c, K, height, width,
                      near: float = 0.2, eps: float = 1e-6):
    """Project 3D Gaussians. Returns 2D means, conics, depths and pixel radii."""
    R = quat_to_rotmat(quats)                       # (N,3,3)
    M = R * scales[:, None, :]                      # R @ diag(s)
    sigma = M @ M.transpose(1, 2)                   # (N,3,3)

    cam = means @ w2c[:3, :3].transpose(0, 1) + w2c[:3, 3]   # (N,3)
    z = cam[:, 2]
    zc = z.clamp_min(eps)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * cam[:, 0] / zc + cx
    v = fy * cam[:, 1] / zc + cy

    N = means.shape[0]
    J = torch.zeros(N, 2, 3, device=means.device, dtype=means.dtype)
    J[:, 0, 0] = fx / zc
    J[:, 0, 2] = -fx * cam[:, 0] / (zc * zc)
    J[:, 1, 1] = fy / zc
    J[:, 1, 2] = -fy * cam[:, 1] / (zc * zc)

    cov = J @ sigma @ J.transpose(1, 2)             # (N,2,2)
    cov = cov + 0.3 * torch.eye(2, device=cov.device, dtype=cov.dtype)

    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    det = (a * c - b * b).clamp_min(1e-9)           # |Σ|
    conic = torch.stack([c / det, -b / det, a / det], -1)   # Σ⁻¹ as (a,b,c)

    tr = a + c
    lam = 0.5 * (tr + torch.sqrt((tr * tr - 4 * det).clamp_min(0.0)))
    radius = torch.ceil(3.0 * torch.sqrt(lam.clamp_min(1e-8)))

    valid = (z > near) & (radius > 0.5)
    valid = valid & (u + radius > 0) & (u - radius < width) & \
            (v + radius > 0) & (v - radius < height)
    radius = torch.where(valid, radius, torch.zeros_like(radius))
    means2d = torch.stack([u, v], -1)
    return dict(means2d=means2d, conic=conic, depth=z, radius=radius, valid=valid)


# ------------------------------------------------------------------ rasterise
def _tile_pairs(means2d, radius, height, width, tile):
    """Assign splats to tiles. Returns padded (T, K) index map and tile grid."""
    N = means2d.shape[0]
    tx = (width + tile - 1) // tile
    ty = (height + tile - 1) // tile

    x0 = torch.floor(means2d[:, 0] - radius).clamp(0, width - 1)
    x1 = torch.ceil(means2d[:, 0] + radius).clamp(0, width - 1)
    y0 = torch.floor(means2d[:, 1] - radius).clamp(0, height - 1)
    y1 = torch.ceil(means2d[:, 1] + radius).clamp(0, height - 1)

    alive = radius > 0
    x0 = torch.where(alive, x0, torch.zeros_like(x0))
    x1 = torch.where(alive, x1, torch.zeros_like(x1))
    y0 = torch.where(alive, y0, torch.zeros_like(y0))
    y1 = torch.where(alive, y1, torch.zeros_like(y1))

    tx0, tx1 = (x0 / tile).long(), (x1 / tile).long()
    ty0, ty1 = (y0 / tile).long(), (y1 / tile).long()
    ntx = (tx1 - tx0 + 1).clamp_min(0)
    nty = (ty1 - ty0 + 1).clamp_min(0)
    counts = (ntx * nty) * alive
    total = int(counts.sum().item())
    if total == 0:
        return None, tx, ty

    gidx = torch.repeat_interleave(torch.arange(N, device=means2d.device), counts)
    starts = torch.cumsum(counts, 0) - counts
    offs = torch.arange(total, device=means2d.device) - \
        torch.repeat_interleave(starts, counts)
    ntx_g = ntx[gidx].clamp_min(1)
    lx = offs % ntx_g
    ly = offs // ntx_g
    tile_id = (ty0[gidx] + ly) * tx + (tx0[gidx] + lx)

    order = torch.argsort(tile_id)
    tile_id = tile_id[order]
    gidx = gidx[order]
    per_tile = torch.bincount(tile_id, minlength=tx * ty)
    tile_starts = torch.cumsum(per_tile, 0) - per_tile
    rank = torch.arange(total, device=means2d.device) - tile_starts[tile_id]
    return dict(tile_id=tile_id, gidx=gidx, rank=rank, per_tile=per_tile,
                tx=tx, ty=ty), tx, ty


def rasterize(means2d, conic, colors, opacities, depths, radius, height, width,
              bg=(1.0, 1.0, 1.0), tile: int = 16, max_per_tile: int = 256,
              chunk: int = 16):
    """Render splats to an image. Returns (rgb (H,W,3), alpha (H,W))."""
    device, dtype = means2d.device, means2d.dtype
    bg = torch.as_tensor(bg, device=device, dtype=dtype)
    packed, tx, ty = _tile_pairs(means2d, radius, height, width, tile)
    if packed is None:
        zero = torch.zeros(height, width, 3, device=device, dtype=dtype)
        return zero + bg, torch.zeros(height, width, device=device, dtype=dtype)

    T = tx * ty
    per_tile = packed["per_tile"]
    K = min(int(per_tile.max().item()), max_per_tile)
    keep = packed["rank"] < K
    pad = torch.full((T, K), -1, dtype=torch.long, device=device)
    pad[packed["tile_id"][keep], packed["rank"][keep]] = packed["gidx"][keep]

    img_chunks, acc_chunks = [], []
    tids = torch.arange(T, device=device)
    for t0 in range(0, T, chunk):
        tid = tids[t0:t0 + chunk]
        idx = pad[tid]                                    # (C,K)
        valid = idx >= 0
        safe = idx.clamp_min(0)

        m = means2d[safe]                                 # (C,K,2)
        con = conic[safe]                                 # (C,K,3)
        col = colors[safe]                                # (C,K,3)
        op = opacities[safe]                              # (C,K)
        dep = depths[safe]                                # (C,K)

        C = tid.shape[0]
        txi = tid % tx
        tyi = tid // tx
        grid = torch.arange(tile, device=device, dtype=dtype)
        gx = (txi[:, None, None] * tile + grid[None, None, :]).expand(C, tile, tile)
        gy = (tyi[:, None, None] * tile + grid[None, :, None]).expand(C, tile, tile)
        px = gx.reshape(C, 1, tile * tile) + 0.5
        py = gy.reshape(C, 1, tile * tile) + 0.5

        dx = px - m[:, :, 0:1]
        dy = py - m[:, :, 1:2]
        power = -0.5 * (con[:, :, 0:1] * dx * dx
                        + 2.0 * con[:, :, 1:2] * dx * dy
                        + con[:, :, 2:3] * dy * dy)
        alpha = torch.exp(power.clamp_max(0.0)) * op[:, :, None]
        alpha = alpha * valid[:, :, None].to(dtype)
        alpha = alpha.clamp(0.0, 0.99)

        dep = torch.where(valid, dep, torch.full_like(dep, 1e9))
        order = torch.argsort(dep, dim=1, stable=True)     # front-to-back per tile
        alpha = torch.gather(alpha, 1, order[:, :, None].expand(-1, -1, tile * tile))
        col = torch.gather(col, 1, order[:, :, None].expand(-1, -1, 3))

        trans = torch.cumprod(
            torch.cat([torch.ones(C, 1, tile * tile, device=device, dtype=dtype),
                       1.0 - alpha], 1), 1)[:, :-1]
        w = alpha * trans
        rgb = (w[:, :, :, None] * col[:, :, None, :]).sum(1) \
            + (1.0 - w.sum(1))[..., None] * bg
        acc = w.sum(1)
        img_chunks.append(rgb.reshape(C, tile, tile, 3))
        acc_chunks.append(acc.reshape(C, tile, tile))

    pad_tiles = (-T) % chunk
    if pad_tiles:
        img_chunks.append(torch.zeros(pad_tiles, tile, tile, 3, device=device, dtype=dtype))
        acc_chunks.append(torch.zeros(pad_tiles, tile, tile, device=device, dtype=dtype))
    img = torch.cat(img_chunks, 0)[:T].reshape(ty, tx, tile, tile, 3)
    acc = torch.cat(acc_chunks, 0)[:T].reshape(ty, tx, tile, tile)
    img = img.permute(0, 2, 1, 3, 4).reshape(ty * tile, tx * tile, 3)[:height, :width]
    acc = acc.permute(0, 2, 1, 3).reshape(ty * tile, tx * tile)[:height, :width]
    return img, acc


# ------------------------------------------------------------------- reference
def rasterize_reference(means2d, conic, colors, opacities, depths, radius,
                        height, width, bg=(1.0, 1.0, 1.0)):
    """Brute-force per-pixel compositing - slow, used only by unit tests."""
    device = means2d.device
    bg = torch.as_tensor(bg, device=device, dtype=means2d.dtype)
    ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=means2d.dtype),
                            torch.arange(width, device=device, dtype=means2d.dtype),
                            indexing="ij")
    px = (xs + 0.5).reshape(-1, 1)
    py = (ys + 0.5).reshape(-1, 1)
    dx = px - means2d[None, :, 0]
    dy = py - means2d[None, :, 1]
    power = -0.5 * (conic[None, :, 0] * dx * dx + 2 * conic[None, :, 1] * dx * dy
                    + conic[None, :, 2] * dy * dy)
    alpha = torch.exp(power.clamp_max(0.0)) * opacities[None, :]
    alpha = torch.where(radius[None, :] > 0, alpha, torch.zeros_like(alpha))
    order = torch.argsort(depths)[None, :].expand(height * width, -1)
    alpha = torch.gather(alpha, 1, order).clamp(0.0, 0.99)
    col = torch.gather(colors[None].expand(height * width, -1, 3), 1,
                       order[..., None].expand(-1, -1, 3))
    trans = torch.cumprod(torch.cat([torch.ones(height * width, 1, device=device),
                                     1.0 - alpha], 1), 1)[:, :-1]
    w = alpha * trans
    rgb = (w[..., None] * col).sum(1) + (1.0 - w.sum(1, keepdim=True)) * bg
    return rgb.reshape(height, width, 3), w.sum(1).reshape(height, width)


# --------------------------------------------------------------------- render
def render_gaussians(model, c2w, K, height, width, bg=(1.0, 1.0, 1.0),
                     near: float = 0.2, tile: int = 16, max_per_tile: int = 256,
                     chunk: int = 16, return_aux: bool = False):
    """Render a GaussianModel from camera-to-world ``c2w`` (OpenCV convention)."""
    w2c = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    R = c2w[:3, :3]
    w2c[:3, :3] = R.transpose(0, 1)
    w2c[:3, 3] = -R.transpose(0, 1) @ c2w[:3, 3]

    proj = project_gaussians(model.xyz, model.scaling(), model.quat, w2c, K,
                             height, width, near=near)
    colors = model.colors(c2w[:3, 3])
    img, acc = rasterize(proj["means2d"], proj["conic"], colors,
                         model.opacity_val().squeeze(-1), proj["depth"], proj["radius"],
                         height, width, bg=bg, tile=tile,
                         max_per_tile=max_per_tile, chunk=chunk)
    if return_aux:
        return img, acc, proj
    return img, acc
