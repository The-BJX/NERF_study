"""Decide the pycolmap pose convention empirically: project 3D points and see
which convention lands them inside the image."""
import sys

import numpy as np
import pycolmap

work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/colmap_p1"
rec = pycolmap.Reconstruction(work + "/0")
cam = next(iter(rec.cameras.values()))
fx, fy, cx, cy = cam.params[:4]
print("camera", cam.model_name, cam.params)

img_id = sorted(rec.images)[0]
im = rec.images[img_id]
R = np.asarray(im.cam_from_world().rotation.matrix())
t = np.asarray(im.cam_from_world().translation)
print("image", im.name, "R det", np.linalg.det(R), "t", np.round(t, 3))

# pick the points with the longest tracks
pts = sorted(rec.points3D.values(), key=lambda p: -len(p.track.elements))[:200]
X = np.array([p.xyz for p in pts])
print("points", len(X), "bbox", np.round(X.min(0), 2), np.round(X.max(0), 2))

for name, Rwc, twc in [("cam_from_world R*X+t", R, t), ("transposed R^T X - R^T t", R.T, -R.T @ t)]:
    Xc = X @ Rwc.T + twc
    uv = np.stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy], 1)
    inside = ((uv[:, 0] > 0) & (uv[:, 0] < cam.width) &
              (uv[:, 1] > 0) & (uv[:, 1] < cam.height) & (Xc[:, 2] > 0))
    print(f"{name}: inside {inside.mean()*100:.1f}%  depth median {np.median(Xc[:,2]):.2f}")

# ground truth: reprojection error stored by COLMAP for these points
errs = []
for p in pts[:100]:
    errs.append(p.error)
print("colmap point errors: median", round(float(np.median(errs)), 3))
for el in list(pts[0].track.elements)[:2]:
    print("  track element", el.image_id, el.point2D_idx)
