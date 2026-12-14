"""Build the green-screen dataset (pos3) from the calibrated poses.

Inputs
  * pos3_motion.json  : axis, axis point, rate, reference board pose, K
  * head_phase.npy    : (N,2) time -> psi (rad) for the object segment
  * the video

For every selected frame we
  1. build the board pose from psi(t) and invert it to get c2w (world = board
     frame, so the object is static and the camera orbits),
  2. green-key the background and keep only (board quad) U (object blob that
     touches the board) - this drops the turntable, its cable, the bright top
     strip and the wooden table,
  3. composite on a constant colour, crop around the object, resize.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .chessboard import PATTERN, SQUARE
from .cylinder_mask import cylinder_labels
from common.sky import sky_image
from .pos3_phase import board_texture, pattern_ncc


def board_corners_3d(pattern=PATTERN, square=SQUARE):
    cols, rows = pattern[0] + 1, pattern[1] + 1
    return np.array([[0, 0, 0], [cols * square, 0, 0],
                     [cols * square, rows * square, 0], [0, rows * square, 0]], np.float32)


def board_pose(psi, mo):
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    G = cv2.Rodrigues(axis * psi)[0]
    return G @ R_ref, G @ t_ref + c - G @ c


def green_mask(bgr, h_lo=25, h_hi=100, s_min=30, v_min=22):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    key = ((hsv[..., 0] > h_lo) & (hsv[..., 0] < h_hi) &
           (hsv[..., 1] > s_min) & (hsv[..., 2] > v_min))
    # shadowed green loses saturation, so fall back on "green channel wins"
    b = bgr[..., 0].astype(np.int16)
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    # dark plastic picks up bounced green: only trust the dominance test where
    # there is enough light, and demand a bigger margin
    dom = (g > b + 14) & (g > r + 14) & (hsv[..., 2] > 45)
    return key | dom


def quad_in_image(R, t, K, dist):
    pts3 = board_corners_3d()
    proj, _ = cv2.projectPoints(pts3, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)
    return proj.reshape(4, 2).astype(np.float32)


def plane_radius_map(shape, R, t, K, dist, axis, c):
    """Per-pixel distance from the turntable axis where the ray meets the plate.

    Pixels whose ray misses the plate plane (above the horizon) get -1: they can
    only be object or background.  This separates the turntable (a large disc
    around the axis) from the board and the figurine by *geometry*, so black
    squares and black parts of the figure are preserved.
    """
    h, w = shape
    r1, r2 = R[:, 0], R[:, 1]
    H = K @ np.column_stack([r1, r2, t])
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full((h, w), -1.0, np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)], 1).astype(np.float64)
    q = pts @ Hinv.T
    ok = np.abs(q[:, 2]) > 1e-9
    xy = np.full((h * w, 2), np.nan)
    xy[ok] = q[ok, :2] / q[ok, 2:3]
    # plane point in camera coords -> distance from the axis line
    P = (xy[:, 0:1] * r1[None, :] + xy[:, 1:2] * r2[None, :] + t[None, :])
    d = P - c[None, :]
    along = d @ axis
    rad = np.linalg.norm(d - along[:, None] * axis[None, :], axis=1)
    rad[~ok] = -1.0
    rad[~np.isfinite(rad)] = -1.0
    return rad.reshape(h, w).astype(np.float32)


def build_mask(bgr, quad, y_table, rad_map=None, r_plate=0.082, pad=6, cyl=None):
    """Foreground from the turntable cylinder (see realcap/cylinder_mask.py).

    cyl is the per-pixel label map: 0 = drop (turntable side, table, background),
    1 = on the top disc (always keep), 2 = ray passes above the plane (object,
    keep unless the green key fires).  Keeping the side of the plate out by
    geometry is what removes the ragged bites the colour-only rule produced.
    """
    h, w = bgr.shape[:2]
    g = green_mask(bgr)
    if cyl is not None:
        cand = ((cyl == 1) | ((cyl == 2) & ~g)).astype(np.uint8)
    else:
        cand = (~g).astype(np.uint8)
        if rad_map is not None:
            cand[(rad_map >= 0) & (rad_map < 0.075)] = 1
        cand[y_table:] = 0
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cand, 8)
    if n <= 1:
        return np.zeros((h, w), bool), np.zeros((h, w), bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = np.zeros((h, w), np.uint8)
    for k in range(1, n):
        comp = (lab == k).astype(np.uint8)
        if stats[k, cv2.CC_STAT_AREA] > 0.25 * stats[biggest, cv2.CC_STAT_AREA]:
            keep |= comp
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # fill only *small* enclosed holes: a large one is a real see-through gap
    # between the hair and the body, and filling it would paste green screen in
    inv = (keep == 0).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 8)
    for k2 in range(1, n2):
        if st2[k2, cv2.CC_STAT_AREA] > 0.02 * h * w:
            continue
        if st2[k2, cv2.CC_STAT_LEFT] == 0 or st2[k2, cv2.CC_STAT_TOP] == 0:
            continue
        if st2[k2, cv2.CC_STAT_LEFT] + st2[k2, cv2.CC_STAT_WIDTH] >= w:
            continue
        if st2[k2, cv2.CC_STAT_TOP] + st2[k2, cv2.CC_STAT_HEIGHT] >= h:
            continue
        hole = (lab2 == k2)
        if g[hole].mean() > 0.5:          # a see-through gap, keep it transparent
            continue
        keep[hole] = 1
    # kill the green spill halo on the silhouette, then re-grow a little
    keep = cv2.erode(keep, np.ones((5, 5), np.uint8))
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    keep = cv2.dilate(keep, np.ones((pad, pad), np.uint8))
    return keep.astype(bool), np.zeros((h, w), bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--phase", default="rate", help=".npy with (N,2): time, psi_rad")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=21.5)
    ap.add_argument("--views", type=int, default=140)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--y-table", type=int, default=1660)
    ap.add_argument("--bg", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    ap.add_argument("--sky", action="store_true",
                    help="composite on the analytic textured sky instead of a flat colour")
    ap.add_argument("--test-every", type=int, default=7)
    ap.add_argument("--crop", default="", help="x0,y0,side (default: mask bbox)")
    ap.add_argument("--bounds", default="", help="xmin,ymin,zmin,xmax,ymax,zmax (world, metres)")
    args = ap.parse_args()

    mo = json.load(open(args.motion))
    if args.bounds:
        v = [float(x) for x in args.bounds.split(",")]
        BOUNDS = (v[:3], v[3:])
    else:
        BOUNDS = ([-0.09, -0.09, -0.17], [0.10, 0.13, 0.02])
    K = np.array(mo["K"]); dist = np.array(mo["dist"])
    axis_v = np.array(mo["axis"]); c_v = np.array(mo["c"])
    if args.phase == "rate":
        # The head segment is a separate run of the turntable: only the *rate*
        # carries over from the tail calibration.  The phase offset is arbitrary
        # - a constant offset just rotates the object in the world, which NeRF
        # does not care about - so we start at zero.
        tt = np.arange(0.0, 600.0, 0.01)
        ph = np.stack([tt, mo["rate"] * tt], 1)
    else:
        ph = np.load(args.phase)
    times, psis = ph[:, 0], ph[:, 1]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    idx = [int(round((args.t0 + (args.t1 - args.t0) * k / max(args.views - 1, 1)) * fps))
           for k in range(args.views)]
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)

    frames, quads = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        psi = float(np.interp(i / fps, times, np.unwrap(psis)))
        R, t = board_pose(psi, mo)
        q = quad_in_image(R, t, K, dist)
        frames.append((i, i / fps, f, psi, R, t, q))
    cap.release()
    print(f"[build] {len(frames)} frames read")

    # union bbox of the masks -> crop
    union = None
    for i, tt, f, psi, R, t, q in frames[::5]:
        cyl, _ = cylinder_labels(f.shape[:2], R, t, K, dist, axis_v, c_v)
        keep, _ = build_mask(f, q, args.y_table, cyl=cyl)
        union = keep if union is None else (union | keep)
    if args.crop:
        cv = [int(v) for v in args.crop.split(",")]
        x0, y0 = cv[0], cv[1]
        cw, ch = (cv[2], cv[2]) if len(cv) == 3 else (cv[2], cv[3])
        cw = min(cw, f.shape[1] - x0)
        ch = min(ch, f.shape[0] - y0)
        res_w, res_h = args.res, int(round(args.res * ch / cw))
        sx, sy = res_w / cw, res_h / ch
        print(f"[build] crop {cw}x{ch} at ({x0},{y0}) -> {res_w}x{res_h}")
        s = sx
        union = None
    else:
        ys, xs = np.nonzero(union)
    if not args.crop:
        side = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.10)
        side = int(min(side, f.shape[0] - 2, f.shape[1] - 2))
        cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        x0 = int(np.clip(cx - side // 2, 0, f.shape[1] - side))
        y0 = int(np.clip(cy - side // 2, 0, f.shape[0] - side))
        cw = ch = side
        res_w, res_h = args.res, args.res
        sx, sy = res_w / cw, res_h / ch
        s = sx
        print(f"[build] crop {cw}x{ch} at ({x0},{y0}) -> {res_w}x{res_h}")

    meta_frames = []
    cover = []
    for k, (i, tt, f, psi, R, t, q) in enumerate(frames):
        cyl, _ = cylinder_labels(f.shape[:2], R, t, K, dist, axis_v, c_v)
        keep, board = build_mask(f, q, args.y_table, cyl=cyl)
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        if args.sky:
            bg_img = sky_image(f.shape[0], f.shape[1], c2w, K)   # (H,W,3) RGB
            out = (np.clip(bg_img, 0, 1)[:, :, ::-1] * 255.0).astype(np.uint8).copy()
        else:
            out = np.empty_like(f)
            out[:] = np.array(args.bg[::-1]) * 255.0
        out[keep] = f[keep]
        out = out[y0:y0 + ch, x0:x0 + cw]
        m = keep[y0:y0 + ch, x0:x0 + cw]
        out = cv2.resize(out, (res_w, res_h),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        mm = cv2.resize(m.astype(np.uint8), (res_w, res_h),
                        interpolation=cv2.INTER_NEAREST) > 0
        cv2.imwrite(os.path.join(args.out, f"images/view_{k:04d}.png"), out)
        cv2.imwrite(os.path.join(args.out, f"masks/view_{k:04d}.png"),
                    (mm * 255).astype(np.uint8))
        split = "test" if (args.test_every and k % args.test_every == 0) else "train"
        meta_frames.append(dict(file=f"images/view_{k:04d}.png",
                                mask=f"masks/view_{k:04d}.png", split=split,
                                c2w=c2w.tolist()))
        cover.append(float(mm.mean()))

    meta = dict(format="nerf_lab/1", name=os.path.basename(args.out.rstrip("/\\")),
                convention="opencv_c2w",
                note="pos3 green-screen turntable; world = board frame at the "
                     "reference pose; unit = metre",
                width=res_w, height=res_h,
                fx=K[0, 0] * sx, fy=K[1, 1] * sy,
                cx=(K[0, 2] - x0) * sx, cy=(K[1, 2] - y0) * sy,
                near=0.10, far=1.2, bg_color=args.bg,
                bounds_min=BOUNDS[0], bounds_max=BOUNDS[1],
                calib=dict(rate=mo["rate"], axis=mo["axis"], crop=[x0, y0, cw, ch],
                           fps=fps, source_video=os.path.abspath(args.video)),
                frames=meta_frames)
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[build] {len(meta_frames)} views {args.res}x{args.res}, coverage "
          f"{np.mean(cover)*100:.1f}% -> {args.out}")


if __name__ == "__main__":
    main()
