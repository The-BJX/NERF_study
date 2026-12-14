"""Check that the prior cylinder stays fully inside the image for every view.

Projects the cylinder surface (top rim, bottom rim and the side) into each camera
and reports the largest intrusion beyond the frame.  If a view clips the
cylinder, the framing must be widened before training - otherwise the prior cuts
away part of the volume the object may occupy.

    python tools/check_cylinder_frame.py --data nerf_lab/data/real_pos3b
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def cylinder_points(centre, radius, z_lo, z_hi, n=180):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([centre[0] + radius * np.cos(th),
                     centre[1] + radius * np.sin(th)], 1)
    pts = []
    for z in (z_lo, z_hi, 0.5 * (z_lo + z_hi)):
        pts.append(np.concatenate([ring, np.full((n, 1), z)], 1))
    # a few vertical generatrices (silhouette extremes are on these)
    for j in range(0, n, n // 8):
        zs = np.linspace(z_lo, z_hi, 12)[:, None]
        pts.append(np.concatenate([np.repeat(ring[j][None, :], len(zs), 0), zs], 1))
    return np.concatenate(pts, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--centre", type=float, nargs=2, default=[0.0283, 0.0304])
    ap.add_argument("--radius", type=float, default=0.075)
    ap.add_argument("--z", type=float, nargs=2, default=[-0.15, 0.01])
    ap.add_argument("--margin", type=float, default=6.0, help="required margin (px)")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    K = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]])
    W, H = meta["width"], meta["height"]
    P = cylinder_points(args.centre, args.radius, args.z[0], args.z[1])

    worst = None
    n_bad = 0
    for f in meta["frames"]:
        c2w = np.array(f["c2w"])
        Xc = (P - c2w[:3, 3]) @ c2w[:3, :3]
        keep = Xc[:, 2] > 1e-4
        uv = (Xc[keep] @ K.T)
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        over = max(-u.min(), u.max() - W, -v.min(), v.max() - H)
        if worst is None or over > worst[0]:
            worst = (over, f["file"], (u.min(), u.max(), v.min(), v.max()))
        if over > 0:
            n_bad += 1
    print(f"[frame] {len(meta['frames'])} views, {W}x{H}")
    print(f"[frame] views where the cylinder leaves the frame: {n_bad}")
    over, name, box = worst
    print(f"[frame] worst view: {os.path.basename(name)}  "
          f"u {box[0]:.1f}..{box[1]:.1f}  v {box[2]:.1f}..{box[3]:.1f}  "
          f"overflow {over:.1f}px")
    if over > 0:
        need = max(W, H) + 2 * over + 2 * args.margin
        print(f"[frame] FAIL: widen the crop by >= {2*over:.0f}px (side ~{need:.0f}px)")
    else:
        margin = min(-box[0] + 0, W - box[1], -box[2], H - box[3])
        print(f"[frame] OK: the whole cylinder is inside (min margin {margin:.1f}px)")


if __name__ == "__main__":
    main()
