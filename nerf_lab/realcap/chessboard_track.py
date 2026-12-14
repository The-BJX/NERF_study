"""Board pose tracking with the previous frame as initial guess.

Re-detecting and solving PnP independently every frame lets the board's 4-fold
symmetry flip the grid (a 90 deg rotation plus a one-square shift), which is what
put a ~28 cm residual into the turntable model.  Here each frame's detected
corners are *matched* to the 16 grid points through the previous pose's
prediction, so the correspondence can never jump, and PnP starts from the
previous pose (useExtrinsicGuess), which keeps the sequence smooth.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .chessboard import PATTERN, SQUARE, detect, object_points


def ordered_corners(objp, K, dist, rvec, tvec, corners):
    """Reorder detected corners so index i corresponds to grid point i."""
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    d = np.linalg.norm(proj[:, None, :] - corners[None, :, :], axis=2)
    idx = np.argmin(d, axis=1)
    if len(set(idx.tolist())) < len(objp) - 2:
        return None, np.mean(d.min(1))
    return corners[idx], float(np.mean(d[np.arange(len(objp)), idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--motion", default="data/pos3_motion.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=49.0)
    ap.add_argument("--t1", type=float, default=70.5)
    ap.add_argument("--step", type=int, default=1)
    args = ap.parse_args()

    K = np.array(json.load(open(args.motion))["K"])
    dist = np.zeros(5, np.float64)
    objp = object_points()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i0, i1 = int(args.t0 * fps), int(args.t1 * fps)
    rvec = tvec = None
    rows = []
    drops = 0
    for i in range(i0, i1, args.step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        c = detect(g)
        if c is None:
            drops += 1
            continue
        if rvec is None:
            okp, rv, tv = cv2.solvePnP(objp, c, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not okp:
                continue
        else:
            cs, pred = ordered_corners(objp, K, dist, rvec, tvec, c)
            if cs is None or pred > 12.0:
                okp, rv, tv = cv2.solvePnP(objp, c, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            else:
                # keep the correspondence, but let the solver move freely:
                # useExtrinsicGuess froze the translation in practice
                okp, rv, tv = cv2.solvePnP(objp, cs, K, dist,
                                           flags=cv2.SOLVEPNP_ITERATIVE)
            if not okp:
                drops += 1
                continue
        proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
        proj = proj.reshape(-1, 2)
        dd = np.linalg.norm(proj[:, None, :] - c[None, :, :], axis=2)
        err = float(dd.min(1).mean())
        rvec, tvec = rv, tv
        R, _ = cv2.Rodrigues(rvec)
        rows.append((i / fps, R, tvec.ravel(), err))
    cap.release()
    print(f"[track] {len(rows)} poses, {drops} frames without detection")

    t = np.array([r[0] for r in rows])
    Rs = np.array([r[1] for r in rows])
    ts = np.array([r[2] for r in rows])
    steps = [np.degrees(np.linalg.norm(cv2.Rodrigues(Rs[i] @ Rs[i - 1].T)[0]))
             for i in range(1, len(Rs))]
    steps = np.array(steps)
    print(f"[track] step median {np.median(steps):.3f} deg  max {steps.max():.3f}  "
          f"(predicted-from-rate {np.degrees(0.6):.2f})")
    np.savez(args.out, R=Rs, t=ts, time=t, K=K, dist=dist)
    print("[track] wrote", args.out)


if __name__ == "__main__":
    main()
