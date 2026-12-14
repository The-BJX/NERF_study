"""Checkerboard calibration for the green-screen turntable capture (pos3).

The board (7x5 squares, 2 cm each) is taped flat on the turntable:
  * intrinsics  <- cv2.calibrateCamera over many board-only frames,
  * board pose  <- cv2.solvePnP per frame,
  * turntable   <- the board pose sequence is a rotation about a fixed axis;
                   the axis and the per-frame angle follow from consecutive
                   relative rotations R_{i+1} R_i^T.

Everything downstream (dataset poses) only needs the axis + angle + one board
pose, so this module stays small.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

PATTERN = (4, 4)          # inner corners (cols, rows) -> 5x5 squares
SQUARE = 0.02             # metres


def object_points(pattern=PATTERN, square=SQUARE) -> np.ndarray:
    cols, rows = pattern
    pts = np.zeros((cols * rows, 3), np.float32)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return pts * square


def detect(gray) -> np.ndarray | None:
    """Sub-pixel checkerboard corners, or None.

    The classic detector is used on purpose: the SB variant reported a spurious
    6x4 pattern on this board (10 px homography residual), while the classic one
    locks onto the true 4x4 grid (0.3 px).
    """
    ok, corners = cv2.findChessboardCorners(
        gray, PATTERN,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    corners = cv2.cornerSubPix(
        gray, corners.astype(np.float32), (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))
    return corners.reshape(-1, 2)


def read_segment(path, t0, t1, step=1):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = []
    i = int(round(t0 * fps))
    end = int(round(t1 * fps))
    while i < end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        out.append((i, i / fps, f))
        i += step
    cap.release()
    return out, fps


def calibrate(dets, shape, pattern=PATTERN, square=SQUARE):
    objp = object_points(pattern, square)
    obj = [objp for _ in dets]
    img = [d[:, None, :].astype(np.float32) for d in dets]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj, img, shape, None, None,
        flags=cv2.CALIB_RATIONAL_MODEL)
    return K, dist, rms, rvecs, tvecs


def axis_from_poses(Rs, ts):
    """Axis direction (camera frame) and per-pair angle."""
    axes, angs = [], []
    for i in range(len(Rs) - 1):
        dR = Rs[i + 1] @ Rs[i].T
        rv, _ = cv2.Rodrigues(dR)
        ang = np.linalg.norm(rv)
        if ang < 1e-6:
            continue
        axes.append(rv.ravel() / ang)
        angs.append(ang)
    axes = np.array(axes)
    # sign-consistent mean
    ref = axes[0]
    axes = np.array([a if a @ ref > 0 else -a for a in axes])
    mean = axes.mean(0)
    mean /= np.linalg.norm(mean)
    return mean, np.array(angs), axes


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4")
    ap.add_argument("--out", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_calib.json")
    ap.add_argument("--t0", type=float, default=38.0)
    ap.add_argument("--t1", type=float, default=70.0)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()

    frames, fps = read_segment(args.video, args.t0, args.t1, args.step)
    print(f"[calib] {len(frames)} frames from {args.t0}-{args.t1}s (fps {fps:.2f})")
    dets, idx, times = [], [], []
    for i, t, f in frames:
        c = detect(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if c is not None:
            dets.append(c); idx.append(i); times.append(t)
    print(f"[calib] board found in {len(dets)}/{len(frames)} frames")
    if len(dets) < 12:
        raise SystemExit("not enough board detections")

    h, w = frames[0][2].shape[:2]
    K, dist, rms, _, _ = calibrate(dets, (w, h))
    print(f"[calib] K fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f} "
          f"rms={rms:.3f}px")
    print(f"[calib] dist {np.round(dist.ravel(), 4)}")

    objp = object_points()
    Rs, ts, good_t = [], [], []
    for c, t in zip(dets, times):
        ok, rvec, tvec = cv2.solvePnP(objp, c, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        Rs.append(R); ts.append(tvec.ravel()); good_t.append(t)
    Rs = np.array(Rs); ts = np.array(ts); good_t = np.array(good_t)
    print(f"[calib] PnP ok for {len(Rs)} frames")

    axis, angs, axes = axis_from_poses(Rs, ts)
    print(f"[calib] axis (camera frame) {np.round(axis, 4)}  "
          f"axis scatter {np.degrees(np.arccos(np.clip(axes @ axis, -1, 1))).mean():.2f} deg")
    dt = np.diff(good_t)
    rate = angs / dt
    print(f"[calib] per-step angle {np.degrees(angs.mean()):.2f} deg over "
          f"{dt.mean():.3f}s -> {np.degrees(rate.mean()):.2f} deg/s "
          f"(period {360/np.degrees(rate.mean()):.2f}s)  std {np.degrees(rate).std():.2f}")

    # board distance from camera (sanity check vs the 14 cm plate)
    print(f"[calib] board centre distance {np.linalg.norm(ts, axis=1).mean()*100:.1f} cm")

    out = dict(pattern=list(PATTERN), square=SQUARE, fps=fps,
               K=K.tolist(), dist=dist.ravel().tolist(), rms=float(rms),
               axis=axis.tolist(), rate=float(rate.mean()),
               period=float(360.0 / np.degrees(rate.mean())),
               first_time=float(good_t[0]), first_R=Rs[0].tolist(),
               first_t=ts[0].tolist(), n_det=len(Rs))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[calib] wrote {args.out}")


if __name__ == "__main__":
    main()
