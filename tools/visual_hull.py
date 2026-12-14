"""Visual hull from the masks -> initial point cloud for 3DGS.

Real captures have no SfM point cloud, so we carve the silhouette cones of all
training views inside the turntable cylinder (centre from the calibration,
radius 7 cm, 20 cm above the plate, unbounded below).  The result doubles as a
pose sanity check: if the poses were inconsistent the hull would come out empty
or doubled.

    python tools/visual_hull.py --data nerf_lab/data/real_pos3 --voxel 0.002
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--voxel", type=float, default=0.002)
    ap.add_argument("--centre", type=float, nargs=2, default=[0.0283, 0.0304])
    ap.add_argument("--radius", type=float, default=0.070)
    ap.add_argument("--z-lo", type=float, default=-0.075)
    ap.add_argument("--z-hi", type=float, default=0.010)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    W, H = meta["width"], meta["height"]
    K = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]])
    cx, cy = args.centre
    vs = args.voxel
    xs = np.arange(cx - args.radius, cx + args.radius + 1e-9, vs)
    ys = np.arange(cy - args.radius, cy + args.radius + 1e-9, vs)
    zs = np.arange(args.z_lo, args.z_hi + 1e-9, vs)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    r2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    pts = pts[r2 <= args.radius ** 2]
    print(f"[hull] {len(pts)} voxels inside the cylinder "
          f"({len(xs)}x{len(ys)}x{len(zs)} at {vs*1000:.1f} mm)")

    keep = np.ones(len(pts), bool)
    colors = np.zeros((len(pts), 3), np.float32)
    seen = np.zeros(len(pts), np.float32)
    train = [f for f in meta["frames"] if f["split"] == "train"]
    for k, f in enumerate(train):
        m = np.asarray(Image.open(os.path.join(args.data, f["mask"])).convert("L"))
        img = np.asarray(Image.open(os.path.join(args.data, f["file"])).convert("RGB"),
                         dtype=np.float32) / 255.0
        c2w = np.array(f["c2w"])
        Xc = (pts[keep] - c2w[:3, 3]) @ c2w[:3, :3]      # world -> camera
        ok = Xc[:, 2] > 1e-3
        uv = (Xc[ok] @ K.T)
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        inside = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        hit = np.zeros(ok.sum(), bool)
        if inside.any():
            idx = np.nonzero(ok)[0][inside]
            ui = u[inside].astype(int); vi = v[inside].astype(int)
            hit_idx = idx[m[vi, ui] > 127]
            hit[inside] = m[vi, ui] > 127
            colors[hit_idx] += img[vi, ui][m[vi, ui] > 127]
            seen[hit_idx] += 1
        sub = np.zeros(len(pts), bool)
        sub[np.nonzero(keep)[0]] = hit
        keep &= sub
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(train)} views, {keep.sum()} voxels", end="\r", flush=True)
    print(f"\n[hull] {keep.sum()} voxels survive {len(train)} silhouettes")

    P = pts[keep]
    C = colors[keep] / np.maximum(seen[keep, None], 1)
    C[seen[keep] == 0] = 0.6
    out = os.path.join(args.data, "points3d.npz")
    np.savez(out, points=P.astype(np.float32), colors=C.astype(np.float32))
    print(f"[hull] wrote {out}  ({len(P)} points)")
    print(f"[hull] extent x {P[:,0].min():.3f}..{P[:,0].max():.3f}  "
          f"y {P[:,1].min():.3f}..{P[:,1].max():.3f}  "
          f"z {P[:,2].min():.3f}..{P[:,2].max():.3f}")
    # preview: project the hull into the first training view
    c2w = np.array(train[0]["c2w"])
    Xc = (P - c2w[:3, 3]) @ c2w[:3, :3]
    uv = Xc @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    img = np.asarray(Image.open(os.path.join(args.data, train[0]["file"])).convert("RGB")).copy()
    for (u, v) in uv[:: max(len(uv) // 3000, 1)]:
        if 0 <= u < W - 1 and 0 <= v < H - 1:
            img[int(v), int(u)] = (255, 0, 0)
    Image.fromarray(img).save(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "_hull_preview.png"))
    print("[hull] preview -> tools/_hull_preview.png")


if __name__ == "__main__":
    main()
