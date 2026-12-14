"""Board-sheet quad detection (works with the figurine in the middle).

The printed sheet is a ruled quad on a black plate, so its four corners stay
visible around the object.  A quad gives a full plane pose (4 point PnP), which
is what the object segment needs - its phase is not continuous with the
board-only segment because the turntable was paused while the object was
removed.
"""
from __future__ import annotations

import cv2
import numpy as np


def green_mask(bgr, h_lo=30, h_hi=95, s_min=60, v_min=40):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] > h_lo) & (hsv[..., 0] < h_hi) &
            (hsv[..., 1] > s_min) & (hsv[..., 2] > v_min))


def order_quad(pts):
    """Order 4 points as tl, tr, br, bl (clockwise, image coords)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def detect_sheet(bgr, min_area_frac=0.002, bright=120, roi=None):
    """Quad of the printed sheet on the plate, or None."""
    h, w = bgr.shape[:2]
    g = green_mask(bgr)
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    m = ((v > bright) & ~g).astype(np.uint8)
    if roi is not None:
        y0, y1 = roi
        keep = np.zeros_like(m)
        keep[y0:y1] = 1
        m = m * keep
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_area_frac * h * w:
        return None
    comp = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_quad(approx)
    return None


def refine_quad(bgr, quad, win=7):
    """Sub-pixel refinement of the four corners (cornerSubPix on a mask edge)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cornerSubPix(g, quad.reshape(-1, 1, 2).astype(np.float32), (win, win),
                            (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                                       30, 0.05)).reshape(4, 2)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"C:\codes\NERF_study\nerf_lab")
    cap = cv2.VideoCapture(r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    for t in [2, 8, 14, 20, 52, 60, 68]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            continue
        q = detect_sheet(f, roi=(950, 1650))
        if q is None:
            print(f"t={t}s  none")
            continue
        qr = refine_quad(f, q)
        area = cv2.contourArea(q.reshape(-1, 1, 2))
        print(f"t={t}s  quad {np.round(qr.ravel(), 1)}  area {area:.0f}")
        vis = f.copy()
        cv2.polylines(vis, [qr.astype(np.int32)], True, (0, 0, 255), 3)
        for k, (x, y) in enumerate(qr):
            cv2.circle(vis, (int(x), int(y)), 9, (0, 255, 255), 2)
            cv2.putText(vis, "TRBL"[k], (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(rf"C:\codes\NERF_study\_frames\quad_{t:02d}.png",
                    cv2.resize(vis, (540, 960)))
    cap.release()
