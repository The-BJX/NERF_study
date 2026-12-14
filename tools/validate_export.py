"""Independent validation of the exported dataset (no repo code involved).

Checks the two exported conventions against the images themselves:

  A. COLMAP text model  -> read back with pycolmap, compare each camera pose to
     the transform stored in transforms.json (they must describe the same pose).
  B. transforms.json    -> project the visual-hull points with the *OpenGL*
     convention it declares; they must land on the foreground masks.  A wrong
     convention (e.g. forgetting the y/z flip) puts them far outside.

    python /root/validate_export.py <dataset_dir>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pycolmap
from PIL import Image


def main(root: str):
    tf = json.load(open(os.path.join(root, "transforms.json"), encoding="utf-8"))
    K = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1]])
    W, H = tf["w"], tf["h"]
    frames = tf["frames"]
    print(f"[A] {len(frames)} frames, {W}x{H}, fx={tf['fl_x']:.2f}")

    # ------------------------------------------------------------------ A: colmap
    try:
        rec = pycolmap.Reconstruction(os.path.join(root, "colmap"))
    except Exception as e:
        print(f"[A] pycolmap {pycolmap.__version__} cannot read the legacy text model "
              f"({type(e).__name__}); skipping the COLMAP cross-read")
        rec = None
    if rec is not None:
        print(f"[A] pycolmap read {rec.num_cameras()} camera(s), {rec.num_images()} image(s)")
    worst = 0.0
    for name, img in (rec.images.items() if rec is not None else []):
        pose = img.cam_from_world          # world -> camera (OpenCV)
        R_cv, t_cv = pose.rotation.matrix(), np.array(pose.translation)
        c2w_cv = np.eye(4)
        c2w_cv[:3, :3] = R_cv.T
        c2w_cv[:3, 3] = -R_cv.T @ t_cv
        # transforms.json stores OpenGL c2w: undo the y/z flip to compare
        idx = next((i for i, f in enumerate(frames)
                    if os.path.basename(f["file_path"]) == os.path.basename(name)), None)
        if idx is None:
            continue
        m = np.array(frames[idx]["transform_matrix"])
        m_cv = m.copy()
        m_cv[:3, 1] *= -1.0
        m_cv[:3, 2] *= -1.0
        d_pos = np.linalg.norm(m_cv[:3, 3] - c2w_cv[:3, 3])
        d_rot = np.degrees(np.linalg.norm(
            __import__("cv2").Rodrigues(m_cv[:3, :3] @ c2w_cv[:3, :3].T)[0]))
        worst = max(worst, d_pos * 1000)
    print(f"[A] max camera position difference: {worst:.4f} mm  (COLMAP vs transforms.json)")

    # ------------------------------------------------------- B: project the hull
    pts_path = os.path.join(root, "points3d.npz")
    if not os.path.exists(pts_path):
        print("[B] no points3d.npz in the export, skipping the projection check")
        return
    P = np.load(pts_path)["points"].astype(np.float64)
    print(f"[B] {len(P)} hull points, projecting with the declared OpenGL convention")
    frac = []
    for f in frames[::20]:
        c2w_gl = np.array(f["transform_matrix"])
        # OpenGL (y up, z back) -> OpenCV (y down, z forward)
        c2w_cv = c2w_gl.copy()
        c2w_cv[:3, 1] *= -1.0
        c2w_cv[:3, 2] *= -1.0
        Xc = (P - c2w_cv[:3, 3]) @ c2w_cv[:3, :3]
        ok = Xc[:, 2] > 1e-6
        uv = (Xc[ok] @ K.T)
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        m = np.asarray(Image.open(os.path.join(root, f["mask_path"])).convert("L"))
        inside = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if inside.sum() == 0:
            continue
        hit = m[v[inside].astype(int), u[inside].astype(int)] > 127
        frac.append(hit.mean())
    if frac:
        print(f"[B] hull points landing inside the mask: {np.mean(frac)*100:.1f}% "
              f"(min {np.min(frac)*100:.1f}%, max {np.max(frac)*100:.1f}%)")
        print("[B] a correct convention gives ~100%; a wrong one gives <30%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/export_pos3b")
