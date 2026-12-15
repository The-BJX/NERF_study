"""Polar-orbit render (out-of-distribution elevation sweep).

The capture is a turntable with a fixed, slightly-raised camera, so the training
views only cover a narrow elevation band.  This renders a *polar* orbit: the
camera sweeps from nearly top-down to nearly horizontal at a fixed azimuth,
which is far outside that band and shows how the model extrapolates.

World frame = the checkerboard frame: +Z is the turntable normal (up), the plate
centres around (0.05, 0.05) m.

    python -m scripts.render_polar --ckpt runs/ngp_p3/ckpt_last.pt \
        --data data/real_pos3 --frames 120
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from common.data import load_scene, write_png
from scripts.render_orbit import build_model
from common.prior import CylinderPrior
from common.sky import sky_color


def look_at(eye, target, up_hint=np.array([0.0, 0.0, -1.0])):
    z = target - eye
    z /= np.linalg.norm(z)
    if abs(float(z @ up_hint)) > 0.999:          # looking straight along up
        up_hint = np.array([1.0, 0.0, 0.0])
    # OpenCV camera frame: x right, y down, z forward (right-handed)
    y = -up_hint
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="ngp", choices=["nerf", "ngp", "3dgs"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--elev-from", type=float, default=85.0)
    ap.add_argument("--elev-to", type=float, default=5.0)
    ap.add_argument("--az-from", type=float, default=0.0)
    ap.add_argument("--az-to", type=float, default=0.0)
    ap.add_argument("--radius", type=float, default=0.28)
    ap.add_argument("--sky", action="store_true")
    ap.add_argument("--cyl-centre", type=float, nargs=2, default=None)
    ap.add_argument("--cyl-radius", type=float, default=0.075)
    ap.add_argument("--cyl-z", type=float, nargs=2, default=[-0.20, 0.02])
    ap.add_argument("--target", type=float, nargs=3, default=[0.0, 0.040, -0.050])
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--n-coarse", type=int, default=64)
    ap.add_argument("--n-importance", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    scene = load_scene(args.data, downscale=args.downscale)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "polar")
    os.makedirs(out, exist_ok=True)

    model, extra = build_model(args.impl, ckpt, scene, device)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    target = np.array(args.target, np.float64)
    prior = None
    if args.cyl_centre is not None:
        prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                              args.cyl_z[0], args.cyl_z[1])
        print(f"[polar] cylinder prior r={prior.r}")
    print(f"[polar] {args.frames} frames, elev {args.elev_from}->{args.elev_to} deg, "
          f"az {args.az_from}->{args.az_to}, r={args.radius} -> {out}")

    from common.volume import render_frame
    for i in range(args.frames):
        u = i / max(args.frames - 1, 1)
        elev = np.deg2rad(args.elev_from + (args.elev_to - args.elev_from) * u)
        az = np.deg2rad(args.az_from + (args.az_to - args.az_from) * u)
        # world up is -Z (the checkerboard normal points away from the camera)
        eye = target + args.radius * np.array([np.cos(elev) * np.cos(az),
                                               np.cos(elev) * np.sin(az),
                                               -np.sin(elev)])
        c2w = torch.tensor(look_at(eye, target), device=device, dtype=torch.float32)
        with torch.no_grad():
            if args.impl == "3dgs":
                from gaussian_splatting.gsplat_backend import render_gaussians_gsplat
                rgb, _ = render_gaussians_gsplat(model, c2w, K, scene.height,
                                                 scene.width, bg=bg,
                                                 sky=(sky_color if args.sky else None))
            else:
                rgb = render_frame(model, c2w, K, scene.height, scene.width,
                                   scene.near, scene.far, args.n_coarse,
                                   args.n_importance, bg=bg, center=center,
                                   radius=radius, model_fine=extra, prior=prior,
                                   sky=(sky_color if args.sky else None))
        write_png(os.path.join(out, f"frame_{i:04d}.png"), rgb.clamp(0, 1).cpu().numpy())
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{args.frames}", end="\r", flush=True)
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()
