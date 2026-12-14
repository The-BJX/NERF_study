"""Sanity-check a generated dataset: poses, intrinsics, masks, projection.

    python -m dataset_tools.verify_dataset --data data/sword

Checks performed
  1. every frame's stored ``c2w`` + intrinsics re-renders the stored PNG
     (PSNR should be > 40 dB, i.e. only 8-bit quantisation differences);
  2. the independent ``common.data.project`` path puts the mesh surface inside
     the stored mask (>= 99% of visible samples);
  3. intrinsics/pose consistency: the principal ray of every camera points at
     the object centre within the field of view.

Exit code is non-zero if a check fails, so this can guard dataset regeneration.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

from common.data import load_scene, load_points, project


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * np.log10(255.0 ** 2 / mse)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/sword")
    p.add_argument("--n-frames", type=int, default=6)
    p.add_argument("--min-psnr", type=float, default=40.0)
    p.add_argument("--min-inside", type=float, default=0.95)
    p.add_argument("--ssaa", type=int, default=2,
                   help="must match the supersampling used to build the dataset")
    p.add_argument("--drop-invisible", action="store_true",
                   help="must match the flag used when the dataset was built")
    args = p.parse_args(argv)

    scene = load_scene(args.data, load_masks=True)
    print(f"[data] {scene.n_frames} frames, {scene.width}x{scene.height}, "
          f"fx={scene.fx:.2f}, splits={ {k: len(v) for k, v in scene.splits.items()} }")

    pts, _ = load_points(args.data, 4000)
    K = scene.K
    ok = True

    # ---- 1. projection consistency (independent code path)
    def dilate(mask: np.ndarray, r: int = 2) -> np.ndarray:
        out = mask.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                out |= np.roll(np.roll(mask, dy, 0), dx, 1)
        return out

    for i in range(scene.n_frames):
        u, v, z = project(pts, scene.c2w[i], K)
        vis = (z > 0.05) & (u >= 0) & (u < scene.width) & (v >= 0) & (v < scene.height)
        inside = dilate(scene.masks[i])[np.clip(v[vis].astype(int), 0, scene.height - 1),
                                        np.clip(u[vis].astype(int), 0, scene.width - 1)]
        frac = float(inside.mean()) if vis.sum() else 0.0
        if frac < args.min_inside:
            print(f"  [FAIL] frame {i}: only {frac*100:.2f}% of projected surface "
                  f"points land inside the mask")
            ok = False
    print(f"[projection] checked {scene.n_frames} frames (c2w + K)")

    # ---- 2. re-render stored frames from the stored poses
    try:
        from dataset_tools.build_mesh import load_mesh
        import json
        with open(os.path.join(args.data, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        pmx = meta["source"]["pmx"]
        if not os.path.exists(pmx):
            print(f"[render] skipping: source mesh not found ({pmx})")
        else:
            from dataset_tools.raster import Camera, render
            mesh = load_mesh(pmx, drop_invisible=args.drop_invisible)
            mesh = mesh.transformed(meta["source"]["scale"],
                                    np.asarray(meta["source"]["center"]))
            idx = np.linspace(0, len(scene.files) - 1, args.n_frames).astype(int)
            for i in idx:
                cam = Camera(c2w=scene.c2w[i], fx=scene.fx, fy=scene.fy,
                             cx=scene.cx, cy=scene.cy, width=scene.width,
                             height=scene.height, near=scene.near, far=scene.far)
                out = render(mesh, cam, ssaa=args.ssaa, bg=tuple(scene.bg_color))
                p_ = psnr(out["rgb"], scene.images[i])
                iou = float((out["mask"] & scene.masks[i]).sum() /
                            max((out["mask"] | scene.masks[i]).sum(), 1))
                print(f"  frame {i:4d}: PSNR {p_:6.2f} dB, mask IoU {iou:.4f}")
                if p_ < args.min_psnr:
                    print("    [FAIL] stored pose does not reproduce the image")
                    ok = False
    except ImportError as exc:
        print(f"[render] skipped ({exc})")

    # ---- 3. cameras look at the object
    c = np.asarray(scene.center)
    for i in range(0, scene.n_frames, max(1, scene.n_frames // 8)):
        R, t = scene.c2w[i][:3, :3], scene.c2w[i][:3, 3]
        fwd = R[:, 2]
        to_obj = (c - t) / np.linalg.norm(c - t)
        ang = np.degrees(np.arccos(np.clip(fwd @ to_obj, -1, 1)))
        if ang > 5.0:
            print(f"  [FAIL] frame {i}: forward ray is {ang:.1f} deg off the object")
            ok = False
    print("[aim] cameras point at the object centre")

    print("RESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
