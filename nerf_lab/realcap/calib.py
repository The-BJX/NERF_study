"""Real-capture pipeline: calibration, background removal and dataset export.

The capture is a fixed camera looking at a turntable (14 cm disc, pearl black)
with a yellow radial label.  Because the plate rotates and the camera does not,
the sequence is equivalent to a camera orbiting a static object - which is
exactly the layout NeRF/3DGS training code expects.

Calibration
-----------
The yellow label centroid traces an ellipse.  We fit

    p(t) = C + M [cos th, sin th] + N [cos 2th, sin 2th],   th = omega t + th0

(the 2nd harmonic absorbs the foreshortening bias of the strip centroid).
SVD(M) gives the projected semi-axes -> camera elevation e = asin(b/a) and
distance d = fx/a (in units of the label radius).  Given e, d and the projected
plate centre C, the pose follows from "the optical axis hits C, zero roll".
All of this is verified by reprojecting the fitted circle.

Background removal
------------------
A per-pixel median over the blank (empty plate) video gives the static room +
plate.  Per frame the object is |I - bg| > tau, cleaned morphologically; the
plate itself is kept (it rotates with the object, so it is consistent), the
room is replaced by a constant colour.
"""

from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

DEFAULT_K = dict(fx=1129.073654803421, fy=1129.073654803421, cx=360.0, cy=640.0,
                 width=720, height=1280)
UP = np.array([0.0, 1.0, 0.0])


# ------------------------------------------------------------------ detection
def label_centroid(frame_bgr, min_area=150):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    r, g, b = [rgb[..., k].astype(np.int16) for k in range(3)]
    m = (r > 150) & (g > 150) & (b < 195) & (g - b > 35) & (r - b > 35) & (g >= r - 12)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[k, cv2.CC_STAT_AREA])
    if area < min_area:
        return None
    return float(cent[k][0]), float(cent[k][1]), area


# ---------------------------------------------------------------------- fit
def _model(p, t):
    C, M, N = p[0:2], p[2:6].reshape(2, 2), p[6:10].reshape(2, 2)
    th = p[10] * t + p[11]
    u = np.stack([np.cos(th), np.sin(th)], 1)
    v = np.stack([np.cos(2 * th), np.sin(2 * th)], 1)
    return C + u @ M.T + v @ N.T


def fit_turntable(t, xy, w0=0.30):
    ell = cv2.fitEllipse(xy.astype(np.float32).reshape(-1, 1, 2))
    (cx, cy), (d1, d2), ang = ell
    a, b = max(d1, d2) / 2, min(d1, d2) / 2
    th = np.deg2rad(ang) + (np.pi / 2 if d2 > d1 else 0.0)
    M0 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([a, b])
    q = (xy - [cx, cy]) @ np.linalg.inv(M0).T
    th0 = float(np.arctan2(q[0, 1], q[0, 0]) - w0 * t[0])
    p0 = np.concatenate([[cx, cy], M0.ravel(), np.zeros(4), [w0, th0]])
    res = least_squares(lambda p: (_model(p, t) - xy).ravel(), p0,
                        loss="soft_l1", f_scale=5.0, max_nfev=5000)
    p = res.x
    M = p[2:6].reshape(2, 2)
    S = np.linalg.svd(M, compute_uv=False)
    r = np.linalg.norm(_model(p, t) - xy, axis=1)
    return dict(C=p[0:2], M=M, a=float(S[0]), b=float(S[1]),
                omega=float(p[10]), theta0=float(p[11]),
                rms=float(np.sqrt(np.mean(r ** 2))), n=len(t))


def label_extent(frame_bgr, C, min_area=150):
    """Farthest yellow pixel from the plate centre - ~the plate rim radius."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    r, g, b = [rgb[..., k].astype(np.int16) for k in range(3)]
    m = (r > 150) & (g > 150) & (b < 195) & (g - b > 35) & (r - b > 35) & (g >= r - 12)
    if m.sum() < min_area:
        return None
    ys, xs = np.nonzero(m)
    return float(np.max(np.hypot(xs - C[0], ys - C[1])))


def fit_phase(t, xy, C, M, w0=0.30):
    """Fit (omega, theta0, 2-theta bias) with the camera geometry held fixed."""
    q = (xy - C) @ np.linalg.inv(M).T
    th0 = float(np.arctan2(q[0, 1], q[0, 0]) - w0 * t[0])

    def res(p):
        th = p[0] * t + p[1]
        u = np.stack([np.cos(th), np.sin(th)], 1)
        v = np.stack([np.cos(2 * th), np.sin(2 * th)], 1)
        pred = C + u @ M.T + v @ p[2:6].reshape(2, 2).T
        return (pred - xy).ravel()

    sol = least_squares(res, np.array([w0, th0, 0, 0, 0, 0]),
                        loss="soft_l1", f_scale=5.0, max_nfev=3000)
    r = np.linalg.norm(res(sol.x).reshape(2, -1).T, axis=1)
    return dict(omega=float(sol.x[0]), theta0=float(sol.x[1]),
                rms=float(np.sqrt(np.mean(r ** 2))), n=len(t))


# ------------------------------------------------------------------- geometry
def _rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def pose_from_ellipse(C, a, b, K):
    """Camera-to-world for a camera looking at the plate centre (pixel C)."""
    e = np.arcsin(np.clip(b / a, 0, 1))
    d = K["fx"] / a
    x0 = (C[0] - K["cx"]) / K["fx"]
    y0 = (C[1] - K["cy"]) / K["fy"]
    w = np.array([x0, y0, 1.0])
    w /= np.linalg.norm(w)
    target = -np.sin(e)
    A, B = w[1], -w[2]
    r = np.hypot(A, B)
    th = np.arctan2(B, A) + np.arccos(np.clip(target / r, -1, 1))
    R = _rx(th)
    dir_c = R @ w
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = -d * dir_c
    return c2w, d, e


def orbit(c2w0, angle_rad):
    """Rotate the camera about the world Y axis (object stays fixed)."""
    out = np.eye(4)
    R = _ry(-angle_rad) @ c2w0[:3, :3]
    out[:3, :3] = R
    out[:3, 3] = _ry(-angle_rad) @ c2w0[:3, 3]
    return out


def project(X, c2w, K):
    R, t = c2w[:3, :3], c2w[:3, 3]
    p = (X - t) @ R
    z = p[..., 2]
    return np.stack([K["fx"] * p[..., 0] / z + K["cx"],
                     K["fy"] * p[..., 1] / z + K["cy"]], -1), z




def phase_offset(t, xy, C, M, omega):
    """Given the geometry from the blank video and omega, estimate theta0 only."""
    q = (xy - C) @ np.linalg.inv(M).T
    phi = np.arctan2(q[:, 1], q[:, 0])
    d = (phi - omega * t + np.pi) % (2 * np.pi) - np.pi
    th0 = float(np.arctan2(np.sin(d).mean(), np.cos(d).mean()))
    resid = (d - th0 + np.pi) % (2 * np.pi) - np.pi
    return dict(theta0=th0, rms_deg=float(np.degrees(np.std(resid))), n=len(t),
                rms_px=float(np.sqrt(np.mean((np.abs(q) - 1.0) ** 2)) * M[0, 0]))


def refine_mask(diff, thresh=14.0, close=21, max_hole_frac=0.12, min_area_frac=0.04):
    """Binary foreground with structural cleanup (fills small interior holes)."""
    m = (diff > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a > min_area_frac * areas.max()]
    m = np.isin(lab, keep).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    h, w = m.shape
    ff = m.copy()
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask2, (0, 0), 1)
    holes = ((m == 0) & (ff == 0)).astype(np.uint8)
    nh, hl, hstats, _ = cv2.connectedComponentsWithStats(holes, 8)
    obj_area = float(m.sum())
    for k in range(1, nh):
        if hstats[k, cv2.CC_STAT_AREA] < max_hole_frac * obj_area:
            m[hl == k] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    return m.astype(bool)


def trimap_alpha(mask, band=4, alpha_soft=None):
    core = cv2.erode(mask.astype(np.uint8), np.ones((band * 2 + 1,) * 2, np.uint8))
    outer = cv2.dilate(mask.astype(np.uint8), np.ones((band * 2 + 1,) * 2, np.uint8))
    a = np.zeros(mask.shape, np.float32)
    a[outer > 0] = 1.0
    a[core > 0] = 1.0
    if alpha_soft is not None:
        band_only = (outer > 0) & (core == 0)
        a[band_only] = alpha_soft[band_only]
    return a


def soft_matte(frame, bg, plate=None, lo=8.0, hi=30.0, bg_color=(1.0, 1.0, 1.0),
               thresh=14.0, band=3):
    """Foreground matte with structural hole filling, composited on a constant.

    The binary mask comes from refine_mask (connected components + small-hole
    filling), so bright regions that match the background - white hair
    highlights - are recovered.  Alpha is 1 in the object core and only soft in
    a thin boundary band, which avoids both the dark fringe of a hard mask and
    the speckle of a fully soft one.
    """
    f = frame.astype(np.float32)
    b = bg.astype(np.float32)
    d = np.abs(f - b).max(2)
    mask = refine_mask(d, thresh=thresh)
    if plate is not None:
        mask = mask | plate
    a_soft = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    a = trimap_alpha(mask, band=band, alpha_soft=a_soft)
    a = cv2.medianBlur((a * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
    white = np.array(bg_color[::-1], np.float32) * 255.0
    out = a[..., None] * f + (1.0 - a[..., None]) * white
    return out.astype(np.uint8), a


# ---------------------------------------------------------------- background
def median_background(video, every=5, max_frames=120):
    cap = cv2.VideoCapture(video)
    frames = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            frames.append(f.astype(np.float32))
        i += 1
        if len(frames) >= max_frames:
            break
    cap.release()
    return np.median(np.stack(frames), 0).astype(np.uint8)


def plate_mask(bg, gray_thresh=95, min_frac=0.02, dilate=6):
    """Mask of the turntable disc in the (static) background image."""
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    m = (g < gray_thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    h, w = m.shape
    best, best_area = None, 0
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < min_frac * h * w:
            continue
        if cent[k][1] < 0.35 * h or bh > 0.8 * h:      # ignore the dark window band
            continue
        if area > best_area:
            best, best_area = k, area
    if best is None:
        return np.zeros(m.shape, bool)
    m = (lab == best).astype(np.uint8)
    ff = m.copy()
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask2, (0, 0), 1)
    m = m | (1 - ff)
    m = cv2.dilate(m, np.ones((dilate * 2 + 1,) * 2, np.uint8))
    return m.astype(bool)


def object_mask(frame, bg, thresh=22, dilate=3, plate=None):
    d = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(2)
    m = (d > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((dilate * 2 + 1,) * 2, np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [i + 1 for i, a in enumerate(areas) if a > 0.05 * areas.max()]
        m = np.isin(lab, keep).astype(np.uint8)
    m = cv2.dilate(m, np.ones((dilate * 2 + 1,) * 2, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # fill holes
    ff = m.copy()
    h, w = m.shape
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask2, (0, 0), 1)
    m = m | (1 - ff)
    m = m.astype(bool)
    if plate is not None:
        m = m | plate
    return m
