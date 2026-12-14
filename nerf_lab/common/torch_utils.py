"""Torch-side helpers shared by the three implementations."""

from __future__ import annotations

import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------ seeding
def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- rays
def rays_for_frames(c2w: torch.Tensor, K: torch.Tensor, height: int, width: int):
    """c2w (N,4,4) -> origins (N,H,W,3), unit directions (N,H,W,3). OpenCV convention."""
    device, dtype = c2w.device, c2w.dtype
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    j, i = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                          torch.arange(width, device=device, dtype=dtype), indexing="ij")
    x = (i + 0.5 - cx) / fx
    y = (j + 0.5 - cy) / fy
    d_cam = torch.stack([x, y, torch.ones_like(x)], -1)              # (H,W,3)
    R = c2w[:, :3, :3]                                                # (N,3,3)
    d = torch.einsum("nij,hwj->nhwi", R, d_cam)
    d = d / d.norm(dim=-1, keepdim=True)
    o = c2w[:, :3, 3][:, None, None, :].expand_as(d)
    return o.contiguous(), d.contiguous()


def rays_for_frame(c2w: torch.Tensor, K: torch.Tensor, height: int, width: int):
    o, d = rays_for_frames(c2w[None], K, height, width)
    return o[0], d[0]


def sample_ray_pixels(scene, frame: int, batch: int, fg_ratio: float, device):
    """Pixel indices for one training batch, mixing foreground and background.

    A 512px render of this asset has ~4% object pixels.  Uniform sampling lets
    the background dominate the density gradient; the network then collapses to
    the empty-scene optimum (transparent everywhere) and never recovers.  Drawing
    ``fg_ratio`` of the rays from the object mask fixes the class imbalance.
    ``fg_ratio=0`` reproduces classic uniform NeRF sampling.
    """
    total = scene.height * scene.width
    if fg_ratio <= 0:
        return torch.randint(0, total, (batch,), device=device)
    fg = scene.fg_pixels[frame]
    if len(fg) == 0:
        return torch.randint(0, total, (batch,), device=device)
    n_fg = int(batch * fg_ratio)
    fg_t = torch.from_numpy(np.asarray(fg)).to(device)
    pick_fg = fg_t[torch.randint(0, len(fg_t), (n_fg,), device=device)]
    pick_bg = torch.randint(0, total, (batch - n_fg,), device=device)
    return torch.cat([pick_fg, pick_bg])


def sphere_clip(origins, dirs, center, radius, near, far):
    """Clip ray intervals against a bounding sphere. Shapes broadcast over (...,3)."""
    oc = origins - center
    b = (dirs * oc).sum(-1)
    c = (oc * oc).sum(-1) - radius ** 2
    disc = b * b - c
    hit = disc > 0
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    t0 = torch.clamp(-b - sq, min=near)
    t1 = torch.clamp(-b + sq, max=far)
    valid = hit & (t1 > t0)
    # fall back to the full interval when the ray misses the sphere
    t0 = torch.where(valid, t0, torch.full_like(t0, near))
    t1 = torch.where(valid, t1, torch.full_like(t1, far))
    return t0, t1


# ------------------------------------------------------------------------ metrics
def mse_to_psnr(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(torch.clamp(mse, min=1e-12))


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return mse_to_psnr(F.mse_loss(pred, gt))


def _gaussian_window(size: int = 11, sigma: float = 1.5, device="cpu"):
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(pred: torch.Tensor, gt: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Mean SSIM for (N,C,H,W) or (H,W,C) images in [0,1]."""
    if pred.dim() == 3:
        pred, gt = pred[None], gt[None]
    pred, gt = pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
    c = pred.shape[1]
    win = _gaussian_window(size, 1.5, pred.device).expand(c, 1, size, size).contiguous()
    pad = size // 2

    def filt(x):
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), win, groups=c)

    mu1, mu2 = filt(pred), filt(gt)
    sigma1 = filt(pred * pred) - mu1 ** 2
    sigma2 = filt(gt * gt) - mu2 ** 2
    sigma12 = filt(pred * gt) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / \
        ((mu1 ** 2 + mu2 ** 2 + c1) * (sigma1 + sigma2 + c2))
    return s.mean()


# ------------------------------------------------------------------------- misc
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum, self.count = 0.0, 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self):
        dt = time.time() - self.t0
        self.t0 = time.time()
        return dt


class TBLogger:
    """Optional tensorboard logger + always-on console printing."""

    def __init__(self, logdir: str, enabled: bool = True):
        self.writer = None
        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                os.makedirs(logdir, exist_ok=True)
                self.writer = SummaryWriter(logdir)
            except Exception:
                print("[logger] tensorboard not available, console only")
        self.step = 0

    def scalar(self, tag: str, value, step: int | None = None):
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step if step is not None else self.step)

    def image(self, tag: str, img: torch.Tensor, step: int | None = None):
        if self.writer is not None:
            self.writer.add_image(tag, img.permute(2, 0, 1).clamp(0, 1),
                                  step if step is not None else self.step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def save_ckpt(path: str, **kwargs):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(kwargs, path)


def c2w_to_w2c(c2w: torch.Tensor) -> torch.Tensor:
    R, t = c2w[..., :3, :3], c2w[..., :3, 3:4]
    w2c = torch.zeros_like(c2w)
    w2c[..., :3, :3] = R.transpose(-1, -2)
    w2c[..., :3, 3:4] = -R.transpose(-1, -2) @ t
    w2c[..., 3, 3] = 1.0
    return w2c
