"""Overlay the 14 cm plate rim and the projected checkerboard on real frames."""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, r"C:\codes\NERF_study\nerf_lab")
from realcap.build_pos3_dataset import board_pose
from realcap.pos3_phase import board_grid_lines, project_lines

VIDEO = r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4"
DATA = r"C:\codes\NERF_study\nerf_lab\data"
OUT = r"C:\codes\NERF_study\_frames\plate_rim"

mo = json.load(open(DATA + r"\pos3_motion.json"))
K = np.array(mo["K"]); dist = np.array(mo["dist"])
axis = np.array(mo["axis"]); c = np.array(mo["c"])
rate = mo["rate"]
RADIUS = 0.07
lines = board_grid_lines()
poses = np.load(DATA + r"\pos3_calib_poses.npz")


def rim(R, t, n=240):
    nrm = R[:, 2]
    den = float(axis @ nrm)
    if abs(den) < 1e-9:
        return None
    centre = c + (float((t - c) @ nrm) / den) * axis
    e1 = R[:, 0] - (R[:, 0] @ nrm) * nrm
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    th = np.linspace(0, 2 * np.pi, n)
    return centre[None, :] + RADIUS * (np.cos(th)[:, None] * e1[None, :] +
                                       np.sin(th)[:, None] * e2[None, :]), centre


def project(pts, frame, colour, thick):
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2).astype(np.int32)


def edge_cost(gray, R, t):
    e = cv2.Canny(gray, 40, 120)
    dt = cv2.distanceTransform(255 - cv2.dilate(e, np.ones((3, 3), np.uint8)),
                               cv2.DIST_L2, 3)
    seg = project_lines(lines, R, t, K, dist)
    pts = []
    for p0, p1 in seg:
        n = max(int(np.linalg.norm(p1 - p0) / 2), 2)
        pts += [p0 + (p1 - p0) * a for a in np.linspace(0, 1, n)]
    p = np.array(pts)
    h, w = dt.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    return float(dt[p[ok, 1].astype(int), p[ok, 0].astype(int)].mean())


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
import os
os.makedirs(OUT, exist_ok=True)
tiles = []
for tt in [2.0, 8.0, 14.0, 20.0, 52.0]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * fps)))
    ok, f = cap.read()
    if not ok:
        continue
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if tt < 45:
        R, t = board_pose(rate * tt, mo)
        # best phase for the visible parts of the board
        best = None
        for pd in np.arange(0, 360, 1.0):
            Rb, tb = board_pose(np.deg2rad(pd), mo)
            cc = edge_cost(g, Rb, tb)
            if best is None or cc < best[0]:
                best = (cc, pd)
        R2, t2 = board_pose(np.deg2rad(best[1]), mo)
        print(f"t={tt}: model phase {np.degrees(rate*tt) % 360:.0f} deg, "
              f"best {best[1]:.0f} deg (cost {best[0]:.2f}px)")
    else:
        k = int(np.argmin(np.abs(poses["time"] - tt)))
        R, t = poses["R"][k], poses["t"][k]
        R2, t2 = R, t
        print(f"t={tt}: measured pose, cost {edge_cost(g, R, t):.2f}px")
    out = rim(R, t)
    if out:
        pts, centre = out
        cv2.polylines(f, [project(pts, f, (0, 0, 255), 4)], True, (0, 0, 255), 4)
        pc = project(centre[None, :], f, (0, 255, 255), 3)[0]
        cv2.drawMarker(f, (int(pc[0]), int(pc[1])), (0, 255, 255),
                       cv2.MARKER_CROSS, 28, 3)
    for p0, p1 in project_lines(lines, R, t, K, dist):
        cv2.line(f, tuple(np.int32(p0)), tuple(np.int32(p1)), (0, 255, 0), 2)
    for p0, p1 in project_lines(lines, R2, t2, K, dist):
        cv2.line(f, tuple(np.int32(p0)), tuple(np.int32(p1)), (255, 255, 0), 2)
    cv2.putText(f, f"t={tt:.0f}s red=14cm rim green=model cyan=best-fit",
                (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)
    cv2.imwrite(os.path.join(OUT, f"rim_{tt:04.0f}.png"), f)
    tiles.append(cv2.resize(f, (440, 782)))
cap.release()
if tiles:
    cv2.imwrite(OUT + r"\sheet.png", np.concatenate(tiles, 1))
    print("wrote", OUT + r"\sheet.png")
