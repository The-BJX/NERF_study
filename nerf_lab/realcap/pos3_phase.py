"""Phase of the object segment by projecting the board grid.

The board segment gives the turntable axis, the rate and one board pose.  The
object segment is a separate run of the same turntable (it was paused while the
object was removed), so its only unknown is the phase psi0 - found by rendering
the board's grid for each candidate psi and scoring the image gradient along the
projected square boundaries.  Only the outer ring of squares is used, because
the figurine covers the middle.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .chessboard import PATTERN, SQUARE, object_points


def board_grid_lines(pattern=PATTERN, square=SQUARE, z=0.0, outer_only=False):
    """3D polyline of the square boundaries (outer ring only)."""
    cols, rows = pattern[0] + 1, pattern[1] + 1     # number of squares
    pts = []
    cx, cy = cols * square / 2, rows * square / 2
    half = 0.5 * min(cols, rows) * square
    # horizontal lines
    for j in range(rows + 1):
        for i in range(cols):
            pts.append(([i * square, j * square, z], [(i + 1) * square, j * square, z]))
    for i in range(cols + 1):
        for j in range(rows):
            pts.append(([i * square, j * square, z], [i * square, (j + 1) * square, z]))
    pts = np.array(pts, np.float32)
    if outer_only:
        mid = pts.mean(axis=1)                     # (N, 2, 3) -> (N,3)
        keep = (np.abs(mid[:, 0] - cx) > 0.55 * half) | (np.abs(mid[:, 1] - cy) > 0.55 * half)
        pts = pts[keep]
    return pts


def project_lines(lines, R, t, K, dist):
    """Project (N,2,3) segments -> list of (p0, p1) image points."""
    P = lines.reshape(-1, 3).astype(np.float64)
    uv, _ = cv2.projectPoints(P, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)
    uv = uv.reshape(-1, 2)
    return uv.reshape(lines.shape[0], 2, 2)


def line_score(gray, seg, radius=1):
    """Mean |gradient| sampled along the projected segments."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = mag.shape
    total, n = 0.0, 0
    for p0, p1 in seg:
        L = int(np.clip(np.linalg.norm(p1 - p0), 8, 400))
        ts = np.linspace(0, 1, L)
        xs = p0[0] + (p1[0] - p0[0]) * ts
        ys = p0[1] + (p1[1] - p0[1]) * ts
        ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
        if ok.sum() < 8:
            continue
        v = cv2.remap(mag, xs.astype(np.float32).reshape(1, -1),
                      ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)
        total += float(v.reshape(-1)[ok].mean())
        n += 1
    return total / max(n, 1)


def track_phase(frames, mo, K, dist, psi_start, win_deg=3.0, step=0.2):
    """Frame-to-frame phase tracking with a narrow search window.

    The board is square, so the pose is ambiguous up to a 90 deg rotation about
    its normal (and 180 deg flips).  Tracking with a +-3 deg window keeps one
    branch for the whole segment, which is all NeRF needs: a *consistent* pose
    sequence, even if it is a global 90 deg rotation away from the truth.
    """
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    lines = board_grid_lines(outer_only=True)
    psi = psi_start
    out = []
    for g in frames:
        best = None
        for pd in np.arange(psi - win_deg, psi + win_deg + 1e-9, step):
            G = cv2.Rodrigues(axis * pd)[0]
            R = G @ R_ref
            t = G @ t_ref + c - G @ c
            s = line_score(g, project_lines(lines, R, t, K, dist))
            if best is None or s > best[0]:
                best = (s, pd)
        psi = best[1]
        out.append((psi, best[0]))
    return out




def board_texture(pattern=PATTERN, square=SQUARE, px_per_m=2000.0):
    """Synthetic black/white checkerboard image in board coordinates."""
    cols, rows = pattern[0] + 1, pattern[1] + 1
    w = int(round(cols * square * px_per_m))
    h = int(round(rows * square * px_per_m))
    tex = np.zeros((h, w), np.float32)
    cell = square * px_per_m
    for i in range(cols):
        for j in range(rows):
            v = 1.0 if (i + j) % 2 == 0 else 0.0
            tex[int(j * cell):int((j + 1) * cell), int(i * cell):int((i + 1) * cell)] = v
    return tex


def pattern_ncc(gray, R, t, K, dist, tex, outer_only=True):
    """Normalised cross-correlation between the rendered board and the image."""
    h, w = gray.shape
    rvec = cv2.Rodrigues(R)[0]
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])
    warped = cv2.warpPerspective(tex, Hm, (w, h), flags=cv2.INTER_LINEAR,
                                 borderValue=-1.0)
    mask = warped >= 0
    if outer_only:
        yy, xx = np.nonzero(mask)
        if len(xx) < 100:
            return -1.0
        cx, cy = xx.mean(), yy.mean()
        keep = (np.abs(xx - cx) > 0.28 * (xx.max() - cx + 1)) | \
               (np.abs(yy - cy) > 0.28 * (yy.max() - cy + 1))
        m2 = np.zeros_like(mask)
        m2[yy[keep], xx[keep]] = True
        mask = m2
    if mask.sum() < 100:
        return -1.0
    a = warped[mask]
    b = gray[mask].astype(np.float32)
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-6 else -1.0


def track_phase_ncc(frames, mo, K, dist, psi_start, win_deg=2.0, step=0.25):
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    tex = board_texture()
    psi = psi_start
    out = []
    for g in frames:
        best = None
        for pd in np.arange(psi - win_deg, psi + win_deg + 1e-9, step):
            G = cv2.Rodrigues(axis * pd)[0]
            R = G @ R_ref
            t = G @ t_ref + c - G @ c
            sc = pattern_ncc(g, R, t, K, dist, tex)
            if best is None or sc > best[0]:
                best = (sc, pd)
        psi = best[1]
        out.append((psi, best[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_motion.json")
    ap.add_argument("--video", default=r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4")
    ap.add_argument("--t", type=float, default=8.0, help="object-segment frame used for the search")
    ap.add_argument("--coarse", type=float, default=2.0, help="coarse step in degrees")
    ap.add_argument("--out", default=r"C:\codes\NERF_study\nerf_lab\data\pos3_phase.json")
    args = ap.parse_args()

    mo = json.load(open(args.motion))
    K = np.array(mo["K"]); dist = np.array(mo["dist"])
    axis = np.array(mo["axis"]); c = np.array(mo["c"])
    R_ref = np.array(mo["R_ref"]); t_ref = np.array(mo["t_ref_vec"])
    rate = mo["rate"]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.t * fps))
    ok, f = cap.read()
    cap.release()
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    lines = board_grid_lines()

    def pose_at(psi):
        G = cv2.Rodrigues(axis * psi)[0]
        R = G @ R_ref
        t = G @ t_ref + c - G @ c
        return R, t

    best = None
    for psi_deg in np.arange(0, 360, args.coarse):
        R, t = pose_at(np.deg2rad(psi_deg))
        seg = project_lines(lines, R, t, K, dist)
        s = line_score(gray, seg)
        if best is None or s > best[0]:
            best = (s, psi_deg)
    print(f"[phase] coarse best {best[1]:.1f} deg (score {best[0]:.2f})")

    lo, hi = best[1] - args.coarse, best[1] + args.coarse
    for psi_deg in np.arange(lo, hi, 0.1):
        R, t = pose_at(np.deg2rad(psi_deg))
        seg = project_lines(lines, R, t, K, dist)
        s = line_score(gray, seg)
        if s > best[0]:
            best = (s, psi_deg)
    print(f"[phase] refined {best[1]:.2f} deg (score {best[0]:.2f})")

    psi_obj0 = np.deg2rad(best[1])
    out = dict(motion=args.motion, t=args.t, psi_obj=float(best[1]),
               score=float(best[0]), rate=rate)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[phase] wrote {args.out}")

    # visual check
    R, t = pose_at(psi_obj0)
    seg = project_lines(lines, R, t, K, dist)
    vis = f.copy()
    for p0, p1 in seg:
        cv2.line(vis, tuple(np.int32(p0)), tuple(np.int32(p1)), (0, 0, 255), 2)
    cv2.imwrite(r"C:\codes\NERF_study\_frames\phase_overlay.png",
                cv2.resize(vis, (540, 960)))


if __name__ == "__main__":
    main()
