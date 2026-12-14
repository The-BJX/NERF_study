"""Render a multi-view training set from an MMD (PMX) model.

The model is a separate weapon PMX (the greatsword "大剑"), which is the easiest
kind of asset for a NeRF demo: it is rigid, has no physics and no animation.

Usage
-----
    python -m dataset_tools.make_sword_dataset \
        --pmx "sample_mmd_model/.../大剑.pmx" --out data/sword --views 180 --test-views 24

Output layout (documented in meta.json, see below)::

    data/sword/
      images/train_0000.png     8-bit sRGB RGB
      masks/train_0000.png      8-bit alpha mask (255 = object)
      meta.json                 intrinsics + per-frame c2w (OpenCV convention)
      transforms_train.json     nerfstudio / instant-ngp compatible (OpenGL c2w)
      transforms_test.json
      colmap/sparse/0/          cameras.txt images.txt points3D.txt  (for 3DGS repos)
      points3d.npz              surface samples + colours (3DGS / Plenoxels init)
      preview.png               contact sheet
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from PIL import Image

from .build_mesh import load_mesh, sample_surface_points
from .raster import Camera, Lighting, render, srgb_to_linear

# ------------------------------------------------------------------ primitives


def halton(n: int, base: int, start: int = 1) -> np.ndarray:
    """Radical inverse, deterministic low-discrepancy sequence."""
    out = np.empty(n, np.float64)
    for k in range(n):
        i, f, r = k + start, 1.0, 0.0
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        out[k] = r
    return out


def look_at_c2w(eye, target=np.zeros(3), up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def orbit_camera(az_deg, el_deg, radius, target=np.zeros(3), fov=40.0, res=512,
                 near=0.05, far=20.0) -> Camera:
    a, e = np.deg2rad(az_deg), np.deg2rad(el_deg)
    eye = np.asarray(target) + radius * np.array(
        [np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    cam = Camera.look_at(eye, target, fov_deg=fov, width=res, height=res, near=near, far=far)
    return cam


# ------------------------------------------------------------------ conversions
def c2w_cv_to_gl(c2w: np.ndarray) -> np.ndarray:
    """OpenCV (x right, y down, z fwd) -> OpenGL (x right, y up, z back)."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return c2w @ flip


# ------------------------------------------------------------------ worker state
_W = {}


def _init_worker(mesh, args):
    _W["mesh"] = mesh
    _W["args"] = args


def _render_one(job):
    idx, split, cam = job
    out = render(_W["mesh"], cam, ssaa=_W["args"].ssaa, light=Lighting(),
                 bg=tuple(_W["args"].bg_color))
    return idx, split, out["rgb"], (out["mask"] * 255).astype(np.uint8), cam


# ------------------------------------------------------------------------ main
def build(args):
    os.makedirs(args.out, exist_ok=True)
    for sub in ("images", "masks", "colmap/sparse/0"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    mesh = load_mesh(args.pmx, drop_invisible=args.drop_invisible)
    lo, hi = mesh.bounds()
    center = 0.5 * (lo + hi)
    extent = float((hi - lo).max())
    scale = args.object_length / extent
    mesh = mesh.transformed(scale, center)
    lo, hi = mesh.bounds()
    print(f"[mesh] tris={len(mesh.tris)} verts={len(mesh.positions)} "
          f"materials={[m.name for m in mesh.materials]}")
    print(f"[mesh] normalized bbox {np.round(lo, 3)} .. {np.round(hi, 3)}")

    radius = args.radius if args.radius else 1.12 * np.linalg.norm(hi - lo) * 0.5 / np.tan(
        np.deg2rad(args.fov) * 0.5)
    print(f"[cam] orbit radius {radius:.3f}, fov {args.fov}, res {args.res}")

    # ---- camera sets: low-discrepancy spiral in (azimuth, elevation)
    n_train, n_test = args.views, args.test_views
    az = 360.0 * halton(n_train, 2, start=1)
    el = args.elev_min + (args.elev_max - args.elev_min) * halton(n_train, 3, start=1)
    rad = radius * (1.0 + args.radius_jitter * (halton(n_train, 5, start=1) - 0.5))

    az_t = 360.0 * halton(n_test, 2, start=97)
    el_t = args.elev_min + (args.elev_max - args.elev_min) * halton(n_test, 3, start=97)

    jobs, frames = [], []
    for i in range(n_train):
        cam = orbit_camera(az[i], el[i], rad[i], fov=args.fov, res=args.res,
                           near=args.near, far=args.far)
        jobs.append((i, "train", cam))
    for i in range(n_test):
        cam = orbit_camera(az_t[i], el_t[i], radius, fov=args.fov, res=args.res,
                           near=args.near, far=args.far)
        jobs.append((i, "test", cam))
    if args.extrapolation:
        for i, (a, e) in enumerate([(45, 82), (225, -75), (135, 70), (315, -45)]):
            cam = orbit_camera(a, e, radius, fov=args.fov, res=args.res,
                               near=args.near, far=args.far)
            jobs.append((i, "test_extrap", cam))

    # ---- render
    results = {}
    if args.workers > 1:
        with mp.Pool(args.workers, initializer=_init_worker,
                     initargs=(mesh, args)) as pool:
            for idx, split, rgb, mask, cam in pool.imap_unordered(_render_one, jobs, chunksize=4):
                results[(split, idx)] = (rgb, mask, cam)
    else:
        _init_worker(mesh, args)
        for job in jobs:
            idx, split, rgb, mask, cam = _render_one(job)
            results[(split, idx)] = (rgb, mask, cam)
            print(f"  {split} {idx:04d}", end="\r", flush=True)
    print()

    # ---- write images + meta
    frames = []
    for split, n in (("train", n_train), ("test", n_test),
                     ("test_extrap", len(jobs) - n_train - n_test if args.extrapolation else 0)):
        for i in range(n):
            rgb, mask, cam = results[(split, i)]
            rel = f"images/{split}_{i:04d}.png"
            mrel = f"masks/{split}_{i:04d}.png"
            Image.fromarray(rgb).save(os.path.join(args.out, rel), optimize=True)
            Image.fromarray(mask).save(os.path.join(args.out, mrel), optimize=True)
            frames.append({
                "file": rel, "mask": mrel, "split": split,
                "c2w": np.round(cam.c2w, 6).tolist(),
            })

    meta = {
        "format": "nerf_lab/1",
        "name": args.name,
        "convention": "opencv_c2w",
        "note": "camera +X right, +Y down, +Z forward; world +Y up; "
                "transforms_*.json use the OpenGL convention (z back)",
        "width": args.res, "height": args.res,
        "fx": float(results[("train", 0)][2].fx),
        "fy": float(results[("train", 0)][2].fy),
        "cx": float(results[("train", 0)][2].cx),
        "cy": float(results[("train", 0)][2].cy),
        "near": args.near, "far": args.far,
        "bg_color": args.bg_color,
        "bounds_min": lo.tolist(), "bounds_max": hi.tolist(),
        "source": {"pmx": os.path.abspath(args.pmx), "center": center.tolist(),
                   "scale": float(scale), "object_length": args.object_length},
        "points": "points3d.npz",
        "frames": frames,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)

    # ---- surface points for 3DGS / point-based initialisation
    rng = np.random.default_rng(args.seed)
    pts, cols = sample_surface_points(mesh, args.points, rng)
    np.savez(os.path.join(args.out, "points3d.npz"), points=pts,
             colors=cols, normals=np.zeros((0, 3), np.float32))
    print(f"[points] {len(pts)} surface samples -> points3d.npz")

    write_transforms_json(args, meta)
    write_colmap(args, meta)

    make_preview(args, meta)
    n_train_imgs = sum(1 for f in frames if f["split"] == "train")
    print(f"\n[done] {args.out}: {n_train_imgs} train, "
          f"{len(frames) - n_train_imgs} test views @ {args.res}x{args.res}")


def write_transforms_json(args, meta):
    """nerfstudio / instant-ngp style transforms.json (OpenGL camera convention)."""
    frames = [f for f in meta["frames"] if f["split"] == "train"]
    test = [f for f in meta["frames"] if f["split"] != "train"]

    def dump(sel, path):
        out = {
            "camera_model": "OPENCV",
            "fl_x": meta["fx"], "fl_y": meta["fy"],
            "cx": meta["cx"], "cy": meta["cy"],
            "w": meta["width"], "h": meta["height"],
            "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
            "camera_angle_x": float(2 * np.arctan(meta["width"] / (2 * meta["fx"]))),
            "frames": [{
                "file_path": os.path.join(args.out, f["file"]).replace("\\", "/"),
                "mask_path": os.path.join(args.out, f["mask"]).replace("\\", "/"),
                "transform_matrix": np.round(c2w_cv_to_gl(np.array(f["c2w"])), 6).tolist(),
            } for f in sel],
        }
        with open(os.path.join(args.out, path), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)

    dump(frames, "transforms_train.json")
    dump(test, "transforms_test.json")


def write_colmap(args, meta):
    """COLMAP text model in OpenCV convention (for the official 3DGS repo)."""
    base = os.path.join(args.out, "colmap", "sparse", "0")
    with open(os.path.join(base, "cameras.txt"), "w", encoding="utf-8") as fh:
        fh.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fh.write(f"1 PINHOLE {meta['width']} {meta['height']} "
                 f"{meta['fx']} {meta['fy']} {meta['cx']} {meta['cy']}\n")

    with open(os.path.join(args.out, "colmap", "sparse", "0", "images.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        lines, points = [], []
        for i, f in enumerate(meta["frames"], start=1):
            c2w = np.array(f["c2w"])
            w2c = np.linalg.inv(c2w)
            R, t = w2c[:3, :3], w2c[:3, 3]
            q = rotmat_to_quat(R)
            name = os.path.basename(f["file"])
            lines.append(f"{i} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
                         f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 {name}\n")
            lines.append("\n")

        # points3D: project every surface sample to get a valid track length
        data = np.load(os.path.join(args.out, "points3d.npz"))
        pts, cols = data["points"], data["colors"]
        if len(pts) > 20000:                      # keep the text model readable
            sel = np.random.default_rng(0).choice(len(pts), 20000, replace=False)
            pts, cols = pts[sel], cols[sel]
        proj = []
        for f in meta["frames"]:
            c2w = np.array(f["c2w"])
            cam = (pts - c2w[:3, 3]) @ c2w[:3, :3]
            z = cam[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = meta["fx"] * cam[:, 0] / z + meta["cx"]
                v = meta["fy"] * cam[:, 1] / z + meta["cy"]
            ok = (z > 0.05) & (u >= 0) & (u < meta["width"]) & (v >= 0) & (v < meta["height"])
            proj.append((ok, u, v))
        for pid in range(len(pts)):
            track = [(i, int(round(proj[i][1][pid])), int(round(proj[i][2][pid])))
                     for i in range(len(proj)) if proj[i][0][pid]][:12]
            if len(track) < 2:
                continue
            rgb = (np.clip(linear_to_srgb255(cols[pid]), 0, 255)).astype(int)
            pts_str = " ".join(f"{i + 1} {u} {v}" for i, u, v in track)
            points.append(f"{pid + 1} {pts[pid][0]:.6f} {pts[pid][1]:.6f} {pts[pid][2]:.6f} "
                          f"{rgb[0]} {rgb[1]} {rgb[2]} 0.5 {pts_str}\n")
        fh.writelines(lines)

    with open(os.path.join(base, "points3D.txt"), "w", encoding="utf-8") as fh:
        fh.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        fh.writelines(points)


def linear_to_srgb255(c):
    c = np.clip(c, 0, 1)
    out = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return out * 255.0


def rotmat_to_quat(R):
    """Rotation matrix -> quaternion (w, x, y, z), robust branch-free variant."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                      (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                      (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                      0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                      (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def make_preview(args, meta):
    picks = [f for f in meta["frames"] if f["split"] == "train"]
    idx = np.linspace(0, len(picks) - 1, 8).astype(int)
    tiles = [np.asarray(Image.open(os.path.join(args.out, picks[i]["file"]))) for i in idx]
    tiles = [np.asarray(Image.fromarray(t).resize((256, 256), Image.LANCZOS)) for t in tiles]
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in (0, 4)]
    sheet = np.concatenate(rows, 0)
    Image.fromarray(sheet).save(os.path.join(args.out, "preview.png"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pmx", required=True, help="path to the weapon PMX file")
    p.add_argument("--out", default="data/sword")
    p.add_argument("--name", default="sword")
    p.add_argument("--views", type=int, default=180, help="number of training views")
    p.add_argument("--test-views", type=int, default=24)
    p.add_argument("--extrapolation", action="store_true", default=True)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--ssaa", type=int, default=2, help="supersampling factor")
    p.add_argument("--fov", type=float, default=40.0)
    p.add_argument("--radius", type=float, default=0.0, help="0 = auto from object length")
    p.add_argument("--radius-jitter", type=float, default=0.10)
    p.add_argument("--object-length", type=float, default=2.0,
                   help="world length the longest bbox axis is normalised to")
    p.add_argument("--elev-min", type=float, default=-25.0)
    p.add_argument("--elev-max", type=float, default=45.0)
    p.add_argument("--near", type=float, default=0.05)
    p.add_argument("--far", type=float, default=20.0)
    p.add_argument("--points", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--drop-invisible", action="store_true",
                   help="drop materials with alpha=0. The PMX marks the shattered "
                        "blade shards this way (MMD toggles them on as an effect); "
                        "by default they are rendered opaque because they are the "
                        "visual body of the flame blade.")
    p.add_argument("--bg-color", type=float, nargs=3, default=[0.94, 0.95, 0.96])
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build(args)


if __name__ == "__main__":
    sys.exit(main())
