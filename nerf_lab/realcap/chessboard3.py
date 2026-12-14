"""Track the 16 board corners with optical flow (no per-frame re-detection).

Re-detecting every frame exposes the checkerboard's 180-degree symmetry: half
the frames come back flipped and the turntable axis estimate explodes.  Instead
we detect once and track the corners with pyramidal Lucas-Kanade, which keeps
the ordering by construction; detection is only used to (re)initialise and to
validate.

    python -m realcap.chessboard3 --t0 38 --t1 70
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .chessboard import PATTERN, SQUARE, detect, object_points

OLD_K = dict(fx=1129.073654803421, fy=1129.073654803421, cx=360.0, cy=640.0, width=720)


def scaled_intrinsics(w, h):
    s = w / OLD_K["width"]
    return np.array([[OLD_K["fx"] * s, 0, OLD_K["cx"] * s],
                     [0, OLD_K["fy"] * s, OLD_K["cy"] * s],
                     [0, 0, 1]], np.float64), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4")
    ap.add_argument("--out", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_calib.json")
    ap.add_argument("--t0", type=float, default=38.0)
    ap.add_argument("--t1", type=float, default=70.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    g0 = None
    K = dist = None
    objp = object_points()
    tracked = None
    times, poses, reproj = [], [], []
    i0, i1 = int(args.t0 * fps), int(args.t1 * fps)
    prev = None
    lost = 0
    for i in range(i0, i1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if K is None:
            K, s = scaled_intrinsics(f.shape[1], f.shape[0])
            dist = np.zeros(5, np.float64)
            print(f"[calib] K fx={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f} (x{s:.2f})")
            c = detect(g)
            if c is None:
                continue
            tracked = c
        elif prev is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, tracked.astype(np.float32),
                                                  None, winSize=(15, 15), maxLevel=3,
                                                  criteria=(cv2.TERM_CRITERIA_EPS +
                                                            cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            st = st.reshape(-1).astype(bool)
            if st.sum() >= 12:
                tracked = nxt
                lost = 0
            else:
                lost += 1
                if lost > 5:
                    c = detect(g)
                    if c is not None:
                        tracked = c
                        lost = 0
                    else:
                        prev = g
                        continue
        prev = g
        # subpixel refresh of the tracked points on the current frame
        ref = cv2.cornerSubPix(g, tracked.astype(np.float32), (9, 9), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03))
        okp, rvec, tvec = cv2.solvePnP(objp, ref, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp:
            continue
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - ref, axis=1).mean())
        if err > 3.0:                      # tracking drifted: re-detect
            c = detect(g)
            if c is not None:
                tracked = c
            continue
        R, _ = cv2.Rodrigues(rvec)
        poses.append((R, tvec.ravel())); times.append(i / fps); reproj.append(err)
        tracked = ref
    cap.release()
    print(f"[calib] {len(poses)} poses, mean reproj {np.mean(reproj):.3f}px")

    Rs = np.array([p[0] for p in poses]); ts = np.array([p[1] for p in poses])
    t = np.array(times)
    axes, angs, dts = [], [], []
    for k in range(len(Rs) - 1):
        dt = t[k + 1] - t[k]
        if dt <= 1e-6 or dt > 0.2:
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
    print(f"[calib] axis {np.round(mean_axis,4)} scatter mean {scat.mean():.2f} "
          f"p95 {np.percentile(scat,95):.2f} deg")
    print(f"[calib] step {np.degrees(angs.mean()):.2f} deg / {dts.mean()*1000:.1f} ms -> "
          f"{rate.mean():.2f} deg/s  std {rate.std():.2f}  period {360/abs(rate.mean()):.2f}s")
    print(f"[calib] board distance {np.linalg.norm(ts, axis=1).mean()*100:.1f} cm")

    np.savez(args.out.replace('.json', '_poses.npz'),
             R=Rs, t=ts, time=t, K=K, dist=dist, axis=mean_axis)
    out = dict(pattern=list(PATTERN), square=SQUARE, fps=fps, K=K.tolist(),
               dist=dist.ravel().tolist(), axis=mean_axis.tolist(),
               rate=float(np.deg2rad(rate.mean())), period=float(360/abs(rate.mean())),
               first_time=float(times[0]), first_R=Rs[0].tolist(),
               first_t=ts[0].tolist(), n_det=len(poses))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[calib] wrote {args.out}")


if __name__ == "__main__":
    main()
