"""Render a turntable video (PNG sequence) from a trained checkpoint.

Works for all three implementations:

    python -m scripts.render_orbit --impl ngp  --ckpt runs/instant_ngp/ckpt_last.pt
    python -m scripts.render_orbit --impl nerf --ckpt runs/nerf_classic/ckpt_last.pt
    python -m scripts.render_orbit --impl 3dgs --ckpt runs/3dgs/ckpt_last.pt

Frames are written to ``<out>/frame_0000.png`` ...; assemble them with ffmpeg:

    ffmpeg -framerate 24 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p orbit.mp4
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from common.data import load_scene, write_png
from common.torch_utils import rays_for_frame  # noqa: F401  (documented import)


def orbit_c2w(az_deg, el_deg, radius, target=(0.0, 0.0, 0.0)):
    a, e = np.deg2rad(az_deg), np.deg2rad(el_deg)
    target = np.asarray(target, np.float64)
    eye = target + radius * np.array(
        [np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    z = target - eye
    z /= np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def build_model(impl: str, ckpt: dict, scene, device):
    if impl in ("nerf", "ngp"):
        if impl == "nerf":
            from nerf_classic.model import build_nerf_pair
            a = ckpt["args"]
            coarse, fine = build_nerf_pair(a["pos_freqs"], a["dir_freqs"],
                                           a["hidden"], a["layers"])
            coarse.load_state_dict(ckpt["coarse"])
            fine.load_state_dict(ckpt["fine"])
            return coarse.to(device).eval(), fine.to(device).eval()
        from instant_ngp.model import NGPModel
        a = ckpt["args"]
        m = NGPModel(scene.bounds_min, scene.bounds_max, n_levels=a["levels"],
                     n_features=a["features"], log2_hash_size=a["log2_hash"],
                     base_res=a["base_res"], max_res=a["max_res"],
                     hidden=a["hidden"], n_hidden=a["n_hidden"])
        m.load_state_dict(ckpt["model"])
        return m.to(device).eval(), None

    from gaussian_splatting.gaussian import GaussianModel
    from gaussian_splatting.rasterizer import render_gaussians
    m = GaussianModel(torch.zeros(1, 3), torch.zeros(1, 3),
                      sh_degree=ckpt["sh_degree"])
    m.load_tensors({k: v.to(device) for k, v in ckpt["model"].items()})
    return m.to(device).eval(), render_gaussians


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", choices=["nerf", "ngp", "3dgs"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data/sword")
    p.add_argument("--out", default="", help="defaults to <ckpt dir>/orbit")
    p.add_argument("--frames", type=int, default=90)
    p.add_argument("--elev", type=float, default=12.0)
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--n-coarse", type=int, default=64)
    p.add_argument("--n-importance", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    scene = load_scene(args.data, downscale=args.downscale)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "orbit")
    os.makedirs(out, exist_ok=True)

    model, extra = build_model(args.impl, ckpt, scene, device)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    tan_half_fov = (0.5 * scene.height) / scene.fx
    radius = 1.12 * scene.radius / tan_half_fov
    radius = max(radius, scene.radius * 2.0)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    r_scene = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    print(f"[orbit] radius {radius:.2f}, {args.frames} frames, {out}")

    for i in range(args.frames):
        az = 360.0 * i / args.frames
        c2w = torch.tensor(orbit_c2w(az, args.elev, radius, scene.center),
                           device=device, dtype=torch.float32)
        with torch.no_grad():
            if args.impl == "3dgs":
                rgb, _ = extra(model, c2w, K, scene.height, scene.width, bg=bg)
            else:
                from common.volume import render_frame
                rgb = render_frame(model, c2w, K, scene.height, scene.width,
                                   scene.near, scene.far, args.n_coarse,
                                   args.n_importance, bg=bg, center=center,
                                   radius=r_scene, model_fine=extra)
        write_png(os.path.join(out, f"frame_{i:04d}.png"), rgb.clamp(0, 1).cpu().numpy())
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.frames}", end="\r", flush=True)
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()
