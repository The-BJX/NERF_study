"""Turntable motion model from the checkerboard pose sequence.

The board rotates rigidly about a fixed axis (u, c) in the camera frame:
    G(psi) = [ R_u(psi) | c - R_u(psi) c ]
so the board pose at time t is G(psi(t)) applied to the pose at t_ref.

We fit (u, c) from the measured poses, then the *whole video* (including the
object segment, where the board is hidden by the figurine) is covered by
psi(t) = rate * (t - t_ref).
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np


def rot_axis_angle(R):
    rv, _ = cv2.Rodrigues(R)
    a = np.linalg.norm(rv)
    return (rv.ravel() / a, a) if a > 1e-9 else (np.zeros(3), 0.0)


def rotation_about(u, ang):
    return cv2.Rodrigues(np.asarray(u, np.float64) * ang)[0]


def fit_circle_2d(pts):
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return np.array([cx, cy]), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_calib.json")
    ap.add_argument("--poses", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_calib_poses.npz")
    ap.add_argument("--out", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_motion.json")
    args = ap.parse_args()

    cal = json.load(open(args.calib))
    d = np.load(args.poses)
    R, t, times = d["R"], d["t"], d["time"]
    axis = np.array(cal["axis"], np.float64)
    print(f"[model] {len(R)} poses, axis {np.round(axis, 4)}")

    # per-frame angle about the axis
    # accumulate *relative* rotations; drop PnP outliers (a few steps jump)
    steps, ok = [], []
    for i in range(1, len(R)):
        u, a = rot_axis_angle(R[i] @ R[i - 1].T)
        sgn = 1.0 if u @ axis > 0 else -1.0
        steps.append(sgn * a)
        ok.append(a < np.deg2rad(3.0))
    steps = np.array(steps); ok = np.array(ok)
    print(f"[model] step outliers dropped: {int((~ok).sum())}/{len(steps)}")
    med_dt = np.median(np.diff(times))
    rate = float(np.median(steps[ok]) / med_dt)
    psi = np.concatenate([[0.0], np.cumsum(steps)])
    A = np.stack([times - times[0], np.ones_like(times)], 1)
    resid = psi - (rate * (times - times[0]))
    print(f"[model] rate {np.degrees(rate):.3f} deg/s  period {360/abs(np.degrees(rate)):.2f}s  "
          f"residual {np.degrees(np.abs(resid).max()):.2f} deg max")

    # axis point c from the translation circle (in the plane perpendicular to u)
    A2 = np.eye(3) - np.outer(axis, axis)
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(axis, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    proj = np.stack([t @ e1, t @ e2], 1)
    c2, radius = fit_circle_2d(proj)
    c = c2[0] * e1 + c2[1] * e2
    print(f"[model] axis point c {np.round(c, 4)} (m), orbit radius {radius*100:.2f} cm")

    # the checkerboard is 180-deg symmetric: a few frames come out flipped.
    # Fix them against the model prediction (flip = rotate 180 deg about the
    # board normal, which is its own z axis).
    Rz180 = cv2.Rodrigues(np.array([0.0, 0.0, np.pi]))[0]
    flips = 0
    for i in range(len(R)):
        dpsi = rate * (times[i] - times[0])
        G = rotation_about(axis, dpsi)
        Rp = G @ R[0]
        err = np.linalg.norm(cv2.Rodrigues(Rp @ R[i].T)[0])
        if err > np.pi / 2:
            R[i] = R[i] @ Rz180
            flips += 1
    print(f"[model] 180-deg flips corrected: {flips}")
    np.savez(args.poses.replace('.npz', '_fixed.npz'), R=R, t=t, time=times)

    # validate: predict poses from the model and compare
    errs, angs = [], []
    for i in range(len(R)):
        dpsi = rate * (times[i] - times[0])
        G = rotation_about(axis, dpsi)
        Rp = G @ R[0]
        tp = G @ t[0] + c - G @ c
        angs.append(np.degrees(np.linalg.norm(cv2.Rodrigues(Rp @ R[i].T)[0])))
        errs.append(np.linalg.norm(tp - t[i]) * 100)
    print(f"[model] prediction: rotation error {np.mean(angs):.3f} deg (max {np.max(angs):.2f}), "
          f"translation error {np.mean(errs):.3f} cm (max {np.max(errs):.2f})")

    out = dict(axis=axis.tolist(), c=c.tolist(), rate=float(rate), psi0=0.0,
               t_ref=float(times[0]), R_ref=R[0].tolist(), t_ref_vec=t[0].tolist(),
               K=cal["K"], dist=cal["dist"], pattern=cal["pattern"],
               square=cal["square"], fps=cal["fps"],
               rot_err_deg=float(np.mean(angs)), trans_err_cm=float(np.mean(errs)))
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[model] wrote {args.out}")


if __name__ == "__main__":
    main()
