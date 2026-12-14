#!/usr/bin/env python
"""Render the ground-truth turntable with the dataset renderer (CPU, numpy).

    python tools/render_gt_orbit.py --frames 60 --res 512

Uses exactly the same mesh normalisation (from data/sword/meta.json) and the
same orbit (radius / 12 deg elevation / 0..360 deg) as scripts/render_orbit.py,
so the frames are pixel-comparable with the reconstructed turntables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nerf_lab"))

from dataset_tools.build_mesh import load_mesh          # noqa: E402
from dataset_tools.raster import Camera, render          # noqa: E402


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "nerf_lab", "data", "sword"))
    ap.add_argument("--out", default=os.path.join(ROOT, "nerf_lab", "docs", "gt_orbit"))
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--elev", type=float, default=12.0)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--ssaa", type=int, default=2)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    mesh = load_mesh(meta["source"]["pmx"], drop_invisible=False)
    mesh = mesh.transformed(meta["source"]["scale"],
                            np.asarray(meta["source"]["center"], np.float64))

    lo = np.asarray(meta["bounds_min"])
    hi = np.asarray(meta["bounds_max"])
    radius_scene = 0.5 * np.linalg.norm(hi - lo)
    fx = meta["fx"] * args.res / meta["width"]
    tan_half_fov = (0.5 * args.res) / fx
    radius = max(1.12 * radius_scene / tan_half_fov, 2.0 * radius_scene)
    fov = 2.0 * np.degrees(np.arctan(0.5 * args.res / fx))
    bg = tuple(meta["bg_color"])
    print(f"[gt] radius {radius:.3f}, fov {fov:.2f}, {args.frames} frames @ {args.res}px")

    os.makedirs(args.out, exist_ok=True)
    for i in range(args.frames):
        c2w = orbit_c2w(360.0 * i / args.frames, args.elev, radius, np.zeros(3))
        cam = Camera(c2w=c2w, fx=fx, fy=fx, cx=0.5 * args.res, cy=0.5 * args.res,
                     width=args.res, height=args.res)
        out = render(mesh, cam, ssaa=args.ssaa, bg=bg)
        Image.fromarray(out["rgb"]).save(os.path.join(args.out, f"frame_{i:04d}.png"))
        print(f"  {i + 1}/{args.frames}", end="\r", flush=True)
    print(f"\n[gt] wrote {args.out}")


if __name__ == "__main__":
    main()
