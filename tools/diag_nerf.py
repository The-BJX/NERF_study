"""Diagnose NeRF training on the server: does density learn at all?

    python tools/diag_nerf.py

Reports
  * the MSE of a constant background image (the "empty scene" baseline),
  * loss / mean accumulated alpha for object-only rays,
  * the same for uniformly sampled rays (the real training distribution).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.data import load_scene
from common.torch_utils import rays_for_frame, sphere_clip
from common.volume import render_rays
from nerf_classic.model import build_nerf_pair


def main():
    device = torch.device("cuda")
    scene = load_scene("data/sword")
    fi = int(scene.indices("train")[0])
    img = torch.tensor(scene.images[fi], device=device, dtype=torch.float32) / 255.0
    bg = torch.tensor(scene.bg_color, device=device)

    empty_mse = float(((img - bg) ** 2).mean())
    print(f"[baseline] constant-background MSE = {empty_mse:.5f} "
          f"(PSNR {-10*np.log10(empty_mse):.2f} dB)")

    mask = torch.tensor(scene.masks[fi], device=device).reshape(-1)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    c2w = torch.tensor(scene.c2w[fi], device=device, dtype=torch.float32)
    o, d = rays_for_frame(c2w, K, scene.height, scene.width)
    o, d = o.reshape(-1, 3), d.reshape(-1, 3)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    t0, t1 = sphere_clip(o, d, center, radius, 1e-3, scene.far)

    def train(mode: str, iters: int = 400):
        coarse, fine = build_nerf_pair(10, 4, 256, 8)
        coarse.to(device); fine.to(device)
        opt = torch.optim.Adam(list(coarse.parameters()) + list(fine.parameters()), lr=5e-4)
        gt_all = img.reshape(-1, 3)
        print(f"\n== mode={mode}")
        for it in range(iters):
            if mode == "object":
                idx = mask.nonzero().squeeze(1)
                sel = idx[torch.randint(len(idx), (1024,), device=device)]
            else:
                sel = torch.randint(0, scene.height * scene.width, (1024,), device=device)
            out = render_rays(coarse, o[sel], d[sel], t0[sel], t1[sel], 64, 128,
                              perturb=True, bg=tuple(float(c) for c in scene.bg_color),
                              model_fine=fine)
            loss = torch.nn.functional.mse_loss(out["rgb"], gt_all[sel])
            loss = loss + torch.nn.functional.mse_loss(out["rgb_coarse"], gt_all[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            if (it + 1) % 100 == 0:
                print(f"  it {it+1:4d} loss {loss.item():.5f} "
                      f"acc {float(out['acc'].mean()):.3f} "
                      f"depth {float(out['depth'].mean()):.3f}")

    train("object")
    train("uniform")


if __name__ == "__main__":
    main()
