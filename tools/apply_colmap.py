#!/usr/bin/env python
"""Replace the meta.json camera poses with COLMAP SfM poses.

    python tools/apply_colmap.py --data data/real_pos1 --work /tmp/colmap_work

Reads the reconstruction written by `colmap_sfm.py`, canonicalises the frame
(origin = point-cloud centroid, +Y = turntable axis from the camera orbit),
rewrites meta.json (keeping a .bak), and prints sanity checks (circle fit of the
camera centres, elevation, radius).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np


def rot_to_y(n):
    """Rotation matrix mapping unit vector n to +Y."""
    n = n / np.linalg.norm(n)
    y = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, y)
    c = float(np.dot(n, y))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", default="/tmp/colmap_work")
    ap.add_argument("--model", default="0")
    ap.add_argument("--no-align", action="store_true")
    args = ap.parse_args()

    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(args.work, args.model))
    print(f"[sfm] {rec.num_reg_images()} images, {rec.num_points3D()} points")

    poses, centers = {}, []
    for image_id, im in rec.images.items():
        c2w = np.eye(4)
        c2w[:3, :3] = np.asarray(im.cam_from_world().rotation.matrix())
        c2w[:3, 3] = np.asarray(im.cam_from_world().translation)
        c2w = np.linalg.inv(c2w)
        poses[im.name] = c2w
        centers.append(c2w[:3, 3])
    centers = np.array(centers)
    pts = np.array([p.xyz for p in rec.points3D.values()])
    print(f"[sfm] points bbox {np.round(pts.min(0), 2)} .. {np.round(pts.max(0), 2)}")
    print(f"[sfm] camera radius mean {np.linalg.norm(centers - pts.mean(0), axis=1).mean():.3f}")

    # canonical frame: origin at the point centroid, +Y along the orbit axis
    if not args.no_align:
        # turntable axis = normal of the plane through the camera centres
        cc = centers - centers.mean(0)
        _, _, vt = np.linalg.svd(cc, full_matrices=False)
        up = vt[2] / np.linalg.norm(vt[2])
        if np.dot(up, np.mean([-poses[n][:3, 1] for n in poses], axis=0)) < 0:
            up = -up
        R = rot_to_y(up)
        c0 = pts.mean(0)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ c0
        poses = {n: T @ p for n, p in poses.items()}
        pts = (pts - c0) @ R.T
        centers = (centers - c0) @ R.T
        print(f"[sfm] aligned: mean up {np.round(up, 3)} -> +Y, centre {np.round(c0, 2)}")
        print(f"[sfm] camera centres y-std {centers[:,1].std():.3f} "
              f"(turntable axis should be vertical)")

    meta_path = os.path.join(args.data, "meta.json")
    if not os.path.exists(meta_path + ".bak"):
        shutil.copy(meta_path, meta_path + ".bak")
    meta = json.load(open(meta_path, encoding="utf-8"))
    used = 0
    for f in meta["frames"]:
        name = os.path.basename(f["file"])
        if name in poses:
            f["c2w"] = poses[name].tolist()
            used += 1
        else:
            f["skip"] = True
    meta["frames"] = [f for f in meta["frames"] if not f.get("skip")]
    # The turntable scene has weak parallax, so triangulated points are noisy;
    # derive a robust object bound from the camera orbit instead.
    cc2 = np.array([np.asarray(p)[:3, 3] for p in poses.values()])
    centre = cc2.mean(0)
    rad = 0.55 * float(np.linalg.norm(cc2 - centre, axis=1).mean())
    lo, hi = centre - rad, centre + rad
    meta["bounds_min"] = lo.tolist()
    meta["bounds_max"] = hi.tolist()
    c2w_arr = np.array(meta["frames"][0]["c2w"])
    c = np.asarray(meta["frames"][0]["c2w"])[:3, 3]
    centers2 = np.array([np.asarray(f["c2w"])[:3, 3] for f in meta["frames"]])
    dists = np.linalg.norm(centers2 - 0.5 * (lo + hi), axis=1)
    rad = float(np.linalg.norm(hi - lo)) / 2
    meta["near"] = float(max(0.05, dists.min() - rad))
    meta["far"] = float(dists.max() + rad)
    meta["calib"]["sfm"] = dict(images=used, points=int(len(pts)),
                                camera_radius=float(np.linalg.norm(centers, axis=1).mean()))
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=1)
    print(f"[done] {used} frames updated, bounds {np.round(lo,2)} .. {np.round(hi,2)}, "
          f"near {meta['near']:.2f} far {meta['far']:.2f}")


if __name__ == "__main__":
    main()
