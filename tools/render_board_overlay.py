"""Render the projected board grid onto frames from both segments.

Tail segment (49 s -> end): poses come from PnP, so the overlay is a direct
check of the calibration.  Head segment (0-22 s): the phase is searched per
frame; if the searched phase advances linearly with the known rate, the
turntable model is valid there too.

    python tools/render_board_overlay.py --every 1.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nerf_lab"))

from realcap.chessboard import object_points                      # noqa: E402
from realcap.pos3_phase import board_grid_lines, line_score, project_lines  # noqa: E402

VIDEO = os.path.join(ROOT, "true_world_data", "pos3_obj_and_blank_with_green.mp4")
DATA = os.path.join(ROOT, "nerf_lab", "data")
OUT = os.path.join(ROOT, "_frames", "board_fit")


def pose_from_psi(psi, mo):
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    G = cv2.Rodrigues(axis * psi)[0]
    return G @ R_ref, G @ t_ref + c - G @ c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--head", default="0,22")
    ap.add_argument("--tail", default="49,70")
    ap.add_argument("--step", type=float, default=2.0, help="coarse search step (deg)")
    args = ap.parse_args()

    mo = json.load(open(os.path.join(DATA, "pos3_motion.json")))
    posez = np.load(os.path.join(DATA, "pos3_calib_poses.npz"))
    Rm, tm, tms = posez["R"], posez["t"], posez["time"]
    K = np.array(mo["K"]); dist = np.array(mo["dist"])
    rate = mo["rate"]
    lines = board_grid_lines()
    lines_outer = board_grid_lines(outer_only=True)
    os.makedirs(OUT, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    h0, h1 = [float(v) for v in args.head.split(",")]
    t0, t1 = [float(v) for v in args.tail.split(",")]

    def frame_at(t):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        return f if ok else None

    report = {"head": [], "tail": []}
    for tag, lo, hi, search in (("head", h0, h1, True), ("tail", t0, t1, False)):
        t = lo
        while t <= hi:
            f = frame_at(t)
            if f is None:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if search:
                best = None
                for pd in np.arange(0, 360, args.step):
                    R, tv = pose_from_psi(np.deg2rad(pd), mo)
                    s = line_score(g, project_lines(lines_outer, R, tv, K, dist))
                    if best is None or s > best[0]:
                        best = (s, pd)
                for pd in np.arange(best[1] - args.step, best[1] + args.step, 0.25):
                    R, tv = pose_from_psi(np.deg2rad(pd), mo)
                    s = line_score(g, project_lines(lines_outer, R, tv, K, dist))
                    if s > best[0]:
                        best = (s, pd)
                psi_deg, score = best[1], best[0]
                # ambiguity: psi and psi+180 score similarly on a symmetric board
                R, tv = pose_from_psi(np.deg2rad(psi_deg), mo)
            else:
                k = int(np.argmin(np.abs(tms - t)))     # use the *measured* pose
                R, tv = Rm[k], tm[k]
                psi_deg = float("nan")
                seg = project_lines(lines, R, tv, K, dist)
                # quantitative fit against the detected corners
                c = cv2.findChessboardCorners(g, (4, 4), flags=cv2.CALIB_CB_ADAPTIVE_THRESH +
                                             cv2.CALIB_CB_NORMALIZE_IMAGE)
                score = float("nan")
                if c[0]:
                    corners = c[1].reshape(-1, 2)
                    objp = object_points()
                    proj, _ = cv2.projectPoints(objp, cv2.Rodrigues(R)[0], tv.reshape(3, 1), K, dist)
                    proj = proj.reshape(-1, 2)
                    d = np.linalg.norm(proj[:, None, :] - corners[None, :, :], axis=2)
                    score = float(d.min(1).mean())
            vis = f.copy()
            for p0, p1 in project_lines(lines, R, tv, K, dist):
                cv2.line(vis, tuple(np.int32(p0)), tuple(np.int32(p1)), (0, 0, 255), 3)
            cv2.putText(vis, f"{tag} t={t:.1f}s psi={psi_deg:.0f} "
                            f"{'score' if search else 'px'}={score:.2f}",
                        (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 0, 0), 3)
            cv2.imwrite(os.path.join(OUT, f"{tag}_{t:05.1f}.png"), vis)
            report[tag].append(dict(t=round(t, 2), psi=round(float(psi_deg), 2),
                                    score=None if np.isnan(score) else round(score, 3)))
            t += args.every
    cap.release()
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)

    # phase linearity over the head segment
    head = [r for r in report["head"] if r["psi"] is not None]
    if len(head) > 3:
        ts = np.array([r["t"] for r in head]); ps = np.rad2deg(np.unwrap(np.deg2rad([r["psi"] for r in head])))
        A = np.stack([ts, np.ones_like(ts)], 1)
        (sl, ic), *_ = np.linalg.lstsq(A, ps, rcond=None)
        res = ps - A @ np.array([sl, ic])
        print(f"[head] searched phase: slope {sl:.2f} deg/s (known {np.degrees(rate):.2f}), "
              f"residual {np.abs(res).max():.1f} deg")
    tail_px = [r["score"] for r in report["tail"] if r["score"] is not None]
    if tail_px:
        print(f"[tail] grid-vs-detected-corner distance: mean {np.mean(tail_px):.2f}px, "
              f"max {np.max(tail_px):.2f}px  ({len(tail_px)} frames)")
    print(f"[done] overlays in {OUT}")


if __name__ == "__main__":
    main()
