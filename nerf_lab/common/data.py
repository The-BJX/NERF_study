"""Dataset loading shared by all three implementations.

Conventions (see ``data/sword/meta.json``):
  * camera: OpenCV, +X right, +Y down, +Z forward, ``c2w`` is camera-to-world;
  * world: right-handed, +Y up;
  * intrinsics: pinhole ``fx, fy, cx, cy`` for a ``H x W`` image;
  * pixel centres are at ``(x + 0.5, y + 0.5)``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class Scene:
    root: str
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float
    far: float
    bg_color: np.ndarray            # (3,) sRGB, 0..1
    c2w: np.ndarray                 # (N, 4, 4) float64
    images: np.ndarray              # (N, H, W, 3) uint8
    masks: np.ndarray               # (N, H, W) bool
    splits: dict[str, np.ndarray] = field(default_factory=dict)
    bounds_min: np.ndarray = None
    bounds_max: np.ndarray = None
    files: list[str] = field(default_factory=list)
    fg_pixels: list[np.ndarray] = field(default_factory=list)

    # ------------------------------------------------------------- properties
    @property
    def n_frames(self) -> int:
        return len(self.c2w)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], np.float64)

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.bounds_min + self.bounds_max)

    @property
    def radius(self) -> float:
        return float(0.5 * np.linalg.norm(self.bounds_max - self.bounds_min))

    def indices(self, split: str = "train") -> np.ndarray:
        if split not in self.splits:
            raise KeyError(f"split {split!r} not in {list(self.splits)}")
        return self.splits[split]

    def split_scene(self, split: str) -> "Scene":
        idx = self.indices(split)
        out = Scene(root=self.root, name=self.name, width=self.width, height=self.height,
                    fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy,
                    near=self.near, far=self.far, bg_color=self.bg_color,
                    c2w=self.c2w[idx], images=self.images[idx], masks=self.masks[idx],
                    splits={split: np.arange(len(idx))},
                    bounds_min=self.bounds_min, bounds_max=self.bounds_max,
                    files=[self.files[i] for i in idx],
                    fg_pixels=[self.fg_pixels[i] for i in idx])
        return out


# --------------------------------------------------------------------- loading
def _load_image(path: str, size: tuple[int, int] | None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BOX)
    return np.asarray(im, np.uint8)


def load_scene(root: str, downscale: int = 1, splits=("train", "test", "test_extrap"),
               load_masks: bool = True) -> Scene:
    with open(os.path.join(root, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("convention") != "opencv_c2w":
        raise ValueError(f"unsupported camera convention {meta.get('convention')!r}")

    w, h = int(meta["width"]), int(meta["height"])
    if downscale > 1:
        if w % downscale or h % downscale:
            raise ValueError(f"downscale {downscale} must divide {w}x{h}")
        w2, h2 = w // downscale, h // downscale
        fx, fy = meta["fx"] / downscale, meta["fy"] / downscale
        cx, cy = meta["cx"] / downscale, meta["cy"] / downscale
    else:
        w2, h2 = w, h
        fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]

    frames = meta["frames"]
    files = [os.path.join(root, f["file"]) for f in frames]
    images = np.stack([_load_image(f, (w2, h2)) for f in files])
    masks = np.ones((len(files), h2, w2), bool)
    if load_masks:
        masks = np.stack([
            np.asarray(Image.open(os.path.join(root, f["mask"])).convert("L")
                       .resize((w2, h2), Image.BOX)) > 127 for f in frames])

    c2w = np.stack([np.asarray(f["c2w"], np.float64) for f in frames])
    split_idx: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        split_idx.setdefault(f.get("split", "train"), []).append(i)

    fg_pixels = [np.nonzero(m.reshape(-1))[0] for m in masks]

    return Scene(root=root, name=meta.get("name", os.path.basename(root)),
                 width=w2, height=h2, fx=fx, fy=fy, cx=cx, cy=cy,
                 near=float(meta.get("near", 0.0)), far=float(meta.get("far", 10.0)),
                 bg_color=np.asarray(meta.get("bg_color", [1.0, 1.0, 1.0]), np.float32),
                 c2w=c2w, images=images, masks=masks,
                 splits={k: np.asarray(v, np.int64) for k, v in split_idx.items()},
                 bounds_min=np.asarray(meta["bounds_min"], np.float64),
                 bounds_max=np.asarray(meta["bounds_max"], np.float64),
                 files=files, fg_pixels=fg_pixels)


# ------------------------------------------------------------------ ray helpers
def pixel_rays(c2w: np.ndarray, K: np.ndarray, height: int, width: int):
    """Return (origins (H,W,3), directions (H,W,3)) in world space, unit dirs."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    i, j = np.meshgrid(np.arange(width, dtype=np.float64),
                       np.arange(height, dtype=np.float64))
    x = (i + 0.5 - cx) / fx
    y = (j + 0.5 - cy) / fy
    d_cam = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    R = c2w[:3, :3]
    d = d_cam @ R.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d.reshape(height, width, 3)
    o = np.broadcast_to(c2w[:3, 3], d.shape).copy()
    return o, d


def project(points: np.ndarray, c2w: np.ndarray, K: np.ndarray):
    """Project world points (…,3) into an image. Returns (u, v, z)."""
    R, t = c2w[:3, :3], c2w[:3, 3]
    p = (points - t) @ R                     # world -> camera (R^T (p-t))
    z = p[..., 2]
    u = K[0, 0] * p[..., 0] / z + K[0, 2]
    v = K[1, 1] * p[..., 1] / z + K[1, 2]
    return u, v, z


def ray_sphere_near_far(origins, dirs, center, radius, near, far):
    """Clip rays against a sphere; returns (t_near, t_far, hit)."""
    oc = origins - center
    b = np.sum(dirs * oc, -1)
    c = np.sum(oc * oc, -1) - radius ** 2
    disc = b * b - c
    hit = disc > 0
    sq = np.sqrt(np.maximum(disc, 0))
    t0 = -b - sq
    t1 = -b + sq
    return np.maximum(t0, near), np.minimum(t1, far), hit & (t1 > near)


def load_points(root: str, max_points: int | None = None):
    data = np.load(os.path.join(root, "points3d.npz"))
    pts, cols = data["points"], data["colors"]
    if max_points is not None and len(pts) > max_points:
        sel = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[sel], cols[sel]
    return pts.astype(np.float32), cols.astype(np.float32)


# ------------------------------------------------------------------ misc helpers
def write_png(path: str, rgb: np.ndarray):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray((np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(path)
