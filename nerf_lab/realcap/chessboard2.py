"""Checkerboard poses with 180-degree disambiguation (5x5 board, 2 cm squares).

An odd x odd checkerboard is invariant under a 180 deg rotation, so the corner
detector may return the grid flipped; that flips the board pose and destroys the
turntable axis.  We disambiguate by continuity: pick the ordering that best
matches the previous frame's pose.

Usage
    python -m realcap.chessboard2 --t0 38 --t1 70 --step 2
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .chessboard import PATTERN, SQUARE, detect, object_points

OLD_K = dict(fx=1129.073654803421, fy=1129.073654803421, cx=360.0, cy=640.0,
             width=720, height=1280)


def scaled_intrinsics(w, h):
    s = w / OLD_K["width"]
    K = np.array([[OLD_K["fx"] * s, 0, OLD_K["cx"] * s],
                  [0, OLD_K["fy"] * s, OLD_K["cy"] * s],
                  [0, 0, 1]], np.float64)
    return K, s


def order_candidates(corners, pattern):
    """The two orderings the detector can return (as-is / rotated 180 deg)."""
    return [corners, corners[::-1].copy()]


def solve_ordered(objp, corners, K, dist):
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1).mean())
    return R, tvec.ravel(), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4")
    ap.add_argument("--out", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_calib.json")
    ap.add_argument("--t0", type=float, default=38.0)
    ap.add_argument("--t1", type=float, default=70.0)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--refine-k", action="store_true",
                    help="refine fx/fy/cx/cy with a constrained model")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    i0, i1 = int(args.t0 * fps), int(args.t1 * fps)
    for i in range(i0, i1, args.step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        c = detect(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if c is not None:
            frames.append((i, i / fps, c, f.shape[:2]))
    cap.release()
    print(f"[calib] {len(frames)} detections over {args.t0}-{args.t1}s")

    h, w = frames[0][3]
    K, s = scaled_intrinsics(w, h)
    dist = np.zeros(5, np.float64)
    print(f"[calib] fixed K from the 720x1280 intrinsics (x{s:.2f}): "
          f"fx={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")

    if args.refine_k:
        objp = object_points()
        obj = [objp for _ in frames]
        img = [f[2][:, None, :].astype(np.float32) for f in frames]
        rms, K2, dist2, _, _ = cv2.calibrateCamera(
            obj, img, (w, h), K.copy(), dist.copy(),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO |
            cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_PRINCIPAL_POINT)
        print(f"[calib] refined K fx={K2[0,0]:.1f} fy={K2[1,1]:.1f} rms={rms:.3f}px")
        K, dist = K2, dist2

    objp = object_points()
    poses, times, idxs = [], [], []
    prev_R, prev_t = None, None
    for i, t, c, _ in frames:
        best = None
        for cand in order_candidates(c, PATTERN):
            r = solve_ordered(objp, cand, K, dist)
            if r is None:
                continue
            R, tv, err = r
            if prev_R is None:
                score = err
            else:
                # continuity: the board rotation between neighbouring frames is small
                dR = R @ prev_R.T
                ang = np.linalg.norm(cv2.Rodrigues(dR)[0])
                score = np.degrees(ang) + 10.0 * err
            if best is None or score < best[0]:
                best = (score, R, tv, err, cand)
        if best is None:
            continue
        _, R, tv, err, cand = best
        prev_R, prev_t = R, tv
        poses.append((R, tv)); times.append(t); idxs.append(i)
    print(f"[calib] solved {len(poses)} poses, mean reproj "
          f"{np.mean([np.linalg.norm(cv2.projectPoints(objp, cv2.Rodrigues(R)[0], tv.reshape(3,1), K, dist)[0].reshape(-1,2) - frames[k][2], axis=1).mean() for k,(R,tv) in enumerate(poses)]):.2f}px")

    Rs = np.array([p[0] for p in poses]); ts = np.array([p[1] for p in poses])
    t = np.array(times)
    axes, angs, dts = [], [], []
    for k in range(len(Rs) - 1):
        dt = t[k + 1] - t[k]
        if dt <= 0:
            continue
        rv, _ = cv2.Rodrigues(Rs[k + 1] @ Rs[k].T)
        a = np.linalg.norm(rv)
        if a < 1e-5:
            continue
        axes.append(rv.ravel() / a); angs.append(a); dts.append(dt)
    axes = np.array(axes)
    axes = np.array([a if a @ axes[0] > 0 else -a for a in axes])
    mean_axis = axes.mean(0); mean_axis /= np.linalg.norm(mean_axis)
    scat = np.degrees(np.arccos(np.clip(axes @ mean_axis, -1, 1)))
    angs = np.array(angs); dts = np.array(dts)
    rate = np.degrees(angs / dts)
    print(f"[calib] axis {np.round(mean_axis,4)}  scatter mean {scat.mean():.2f} max {scat.max():.2f} deg")
    print(f"[calib] per-step {np.degrees(angs.mean()):.2f} deg / {dts.mean():.3f}s -> "
          f"{rate.mean():.2f} deg/s  std {rate.std():.2f}  period {360/abs(rate.mean()):.2f}s")

    np.savez(args.out.replace('.json', '_poses.npz'),
             R=Rs, t=ts, time=t, K=K, dist=dist, axis=mean_axis)
    out = dict(pattern=list(PATTERN), square=SQUARE, fps=fps, K=K.tolist(),
               dist=dist.ravel().tolist(), axis=mean_axis.tolist(),
               rate=float(np.deg2rad(rate.mean())),
               period=float(360.0 / abs(rate.mean())),
               first_time=float(times[0]), first_R=Rs[0].tolist(),
               first_t=ts[0].tolist(), n_det=len(poses))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[calib] wrote {args.out}")


if __name__ == "__main__":
    main()
