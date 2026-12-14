"""Draw the 14 cm turntable rim (plate disc) on a frame, in the plate plane.

The plate is a disc of radius 7 cm centred on the rotation axis and lying in the
board plane, so the circle is fully determined by the calibration:
  * plane = board plane at that frame (normal R[:,2], point t),
  * centre = intersection of the rotation axis (c, u) with that plane,
  * rim = centre + 7 cm (cos, sin) in the plane's two in-plane axes.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, r"C:\codes\NERF_study\nerf_lab")
from realcap.build_pos3_dataset import board_pose

VIDEO = r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4"
DATA = r"C:\codes\NERF_study\nerf_lab\data"

mo = json.load(open(DATA + r"\pos3_motion.json"))
K = np.array(mo["K"]); dist = np.array(mo["dist"])
axis = np.array(mo["axis"]); c = np.array(mo["c"])
rate = mo["rate"]

RADIUS = 0.07          # 14 cm diameter plate


def rim_points(R, t, n=180):
    # intersection of the axis line with the board plane
    nrm = R[:, 2]
    denom = float(axis @ nrm)
    if abs(denom) < 1e-9:
        return None
    lam = float((t - c) @ nrm) / denom
    centre = c + lam * axis
    e1 = R[:, 0] - (R[:, 0] @ nrm) * nrm
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    th = np.linspace(0, 2 * np.pi, n)
    pts = centre[None, :] + RADIUS * (np.cos(th)[:, None] * e1[None, :] +
                                      np.sin(th)[:, None] * e2[None, :])
    return pts, centre


def draw(pts_cam, frame, colour, thick=3):
    uv, _ = cv2.projectPoints(pts_cam, np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(-1, 2).astype(np.int32)
    cv2.polylines(frame, [uv], True, colour, thick)


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
tiles = []
for tt in [2.0, 8.0, 14.0, 20.0, 52.0]:
    psi = rate * tt if tt < 45 else rate
    R, t = board_pose(psi, mo) if tt < 45 else board_pose(0.0, mo)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * fps)))
    ok, f = cap.read()
    if not ok:
        continue
    out = rim_points(R, t)
    if out is not None:
        pts, centre = out
        draw(pts, f, (0, 0, 255), 4)                       # plate rim
        uvc, _ = cv2.projectPoints(centre.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
        cv2.drawMarker(f, tuple(np.int32(uvc.ravel())), (0, 255, 255), cv2.MARKER_CROSS, 30, 3)
    cv2.putText(f, f"t={tt:.0f}s  rim r=7cm", (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 0), 3)
    tiles.append(cv2.resize(f, (400, 711)))
cap.release()
if tiles:
    cv2.imwrite(r"C:\codes\NERF_study\_frames\plate_rim.png", np.concatenate(tiles, 1))
    print("wrote _frames/plate_rim.png", len(tiles), "tiles")
