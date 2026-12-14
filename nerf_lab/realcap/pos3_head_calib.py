"""Calibrate the object segment on its own (the camera moved between segments).

Model: the board pose in the head segment is the tail model left-multiplied by
an unknown rigid transform  X_cam' = [R_d | t_d] X_cam  (the camera moved):

    R'(psi) = R_d R(psi),      t'(psi) = R_d t(psi) + t_d

Unknowns: 6 (R_d, t_d) + one psi per selected frame.  The objective is the mean
distance from the projected board grid points to the nearest image edge, which
ignores the occluded interior automatically (edges there simply do not exist,
so those points contribute a constant and do not bias the optimum).

    python -m realcap.pos3_head_calib --motion data/pos3_motion.json ...
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
from scipy.optimize import minimize

from .pos3_phase import board_grid_lines, project_lines


def edge_distance(gray):
    e = cv2.Canny(gray, 40, 120)
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)


def sample_cost(dt, pts):
    h, w = dt.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w - 1) & (pts[:, 1] >= 0) & (pts[:, 1] < h - 1)
    if ok.sum() < 40:
        return 30.0
    return float(dt[pts[ok, 1].astype(int), pts[ok, 0].astype(int)].mean())


def grid_points(R, t, K, dist, lines):
    seg = project_lines(lines, R, t, K, dist)
    pts = []
    for p0, p1 in seg:
        n = max(int(np.linalg.norm(p1 - p0) / 2), 2)
        for a in np.linspace(0, 1, n):
            pts.append(p0 + (p1 - p0) * a)
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=0.5)
    ap.add_argument("--t1", type=float, default=21.0)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    mo = json.load(open(args.motion))
    K = np.array(mo["K"]); dist = np.array(mo["dist"])
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    rate = mo["rate"]
    lines = board_grid_lines()

    def board_pose(psi):
        G = cv2.Rodrigues(axis * psi)[0]
        return G @ R_ref, G @ t_ref + c - G @ c

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ts = np.linspace(args.t0, args.t1, args.n)
    dts, ps0 = [], []
    for tt in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * fps)))
        ok, f = cap.read()
        if not ok:
            raise SystemExit("cannot read frame")
        dts.append(edge_distance(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
        ps0.append(0.0)
    cap.release()
    print(f"[head] {args.n} frames, {args.t0}-{args.t1}s")

    def unpack(p):
        Rd = cv2.Rodrigues(p[0:3])[0]
        td = p[3:6]
        psi = np.concatenate([[0.0], p[6:]])       # first frame fixes the gauge
        return Rd, td, psi

    def cost(p):
        Rd, td, psi = unpack(p)
        tot = 0.0
        for k in range(args.n):
            R, t = board_pose(psi[k] if k else 0.0)
            R2 = Rd @ R
            t2 = Rd @ t + td
            tot += sample_cost(dts[k], grid_points(R2, t2, K, dist, lines))
        return tot / args.n

    # initial translation guess from the image shift measured earlier (~150 px)
    depth = float(np.linalg.norm(t_ref))
    t0 = np.array([150.0 * depth / K[0, 0], 0.0, 0.0])
    p0 = np.concatenate([[0, 0, 0], t0, np.zeros(args.n - 1)])
    print(f"[head] init cost {cost(p0):.2f}px  (depth {depth:.3f} m)")

    res = minimize(cost, p0, method="Powell",
                   options=dict(maxfev=20000, xtol=1e-4, ftol=1e-4))
    Rd, td, psi = unpack(res.x)
    print(f"[head] optimised cost {res.fun:.2f}px")
    print(f"[head] dR {np.round(cv2.Rodrigues(Rd)[0].ravel(), 4)}  dt {np.round(td, 4)} m")
    print(f"[head] psi (deg) {np.round(np.degrees(psi), 1)}")
    np.savez(args.out.replace(".json", "_head.npz"), Rd=Rd, td=td, psi=psi, t=ts)
    json.dump(dict(Rd=Rd.tolist(), td=td.tolist(), psi=psi.tolist(), t=ts.tolist(),
                   cost=float(res.fun)), open(args.out, "w"), indent=1)
    print(f"[head] wrote {args.out}")


if __name__ == "__main__":
    main()
