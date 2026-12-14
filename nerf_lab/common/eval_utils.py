"""Shared evaluation loop (PSNR / SSIM on the held-out split)."""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from common.data import write_png
from common.torch_utils import psnr, ssim
from common.volume import render_frame


@torch.no_grad()
def evaluate(model_coarse, model_fine, scene, device, n_images: int, out_dir: str,
             step: int, n_coarse: int = 64, n_importance: int = 128,
             split: str = "test", save: bool = True, prior=None, sky=None):
    was_training = model_coarse.training
    model_coarse.eval()
    if model_fine is not None:
        model_fine.eval()
    idx = scene.indices(split)[:n_images]
    if save:
        os.makedirs(out_dir, exist_ok=True)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)

    ps, ss, t0 = [], [], time.time()
    for i in idx:
        c2w = torch.tensor(scene.c2w[i], device=device, dtype=torch.float32)
        rgb = render_frame(model_coarse, c2w, K, scene.height, scene.width,
                           scene.near, scene.far, n_coarse, n_importance, bg=bg,
                           center=center, radius=radius, model_fine=model_fine,
                           prior=prior, sky=sky)
        gt = torch.tensor(scene.images[i], device=device, dtype=torch.float32) / 255.0
        ps.append(psnr(rgb, gt).item())
        ss.append(ssim(rgb, gt).item())
        if save:
            write_png(os.path.join(out_dir, f"iter{step:06d}_{split}{i:04d}.png"),
                      rgb.cpu().numpy())
    if was_training:
        model_coarse.train()
        if model_fine is not None:
            model_fine.train()
    return float(np.mean(ps)), float(np.mean(ss)), time.time() - t0
