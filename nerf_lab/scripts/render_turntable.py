"""Render a turntable video along the *real* captured camera trajectory.

Unlike render_orbit.py (synthetic orbit), this samples the fitted turntable
model, so the result lines up with the training views and shows what the model
actually learned from them.

    python -m scripts.render_turntable --ckpt runs/ngp_p3/ckpt_last.pt \
        --data data/real_pos3 --motion data/pos3_motion.json --frames 120
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch

from common.data import load_scene, write_png
from scripts.render_orbit import build_model
from common.prior import CylinderPrior
from common.sky import sky_color


def board_pose(psi, mo):
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    G = cv2.Rodrigues(axis * psi)[0]
    return G @ R_ref, G @ t_ref + c - G @ c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="ngp", choices=["nerf", "ngp", "3dgs"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--sky", action="store_true")
    ap.add_argument("--cyl-centre", type=float, nargs=2, default=None)
    ap.add_argument("--cyl-radius", type=float, default=0.075)
    ap.add_argument("--cyl-z", type=float, nargs=2, default=[-0.15, 0.01])
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--n-coarse", type=int, default=64)
    ap.add_argument("--n-importance", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    scene = load_scene(args.data, downscale=args.downscale)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "turntable")
    os.makedirs(out, exist_ok=True)
    mo = json.load(open(args.motion))
    prior = None
    if args.cyl_centre is not None:
        prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                              args.cyl_z[0], args.cyl_z[1])
        print(f"[turntable] cylinder prior r={prior.r} z {prior.z_lo}..{prior.z_hi}")

    model, extra = build_model(args.impl, ckpt, scene, device)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    print(f"[turntable] {args.frames} frames -> {out}")

    for i in range(args.frames):
        psi = 2 * np.pi * i / args.frames
        R, t = board_pose(psi, mo)
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        c2w = torch.tensor(c2w, device=device, dtype=torch.float32)
        with torch.no_grad():
            from common.volume import render_frame
            rgb = render_frame(model, c2w, K, scene.height, scene.width,
                               scene.near, scene.far, args.n_coarse,
                               args.n_importance, bg=bg, center=center,
                               radius=radius, model_fine=extra, prior=prior, sky=(sky_color if args.sky else None))
        write_png(os.path.join(out, f"frame_{i:04d}.png"), rgb.clamp(0, 1).cpu().numpy())
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{args.frames}", end="\r", flush=True)
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()
