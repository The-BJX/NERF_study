"""Preview of the dataset crop: full frame + crop box + cropped composite."""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, r"C:\codes\NERF_study\nerf_lab")
from realcap.build_pos3_dataset import (board_pose, build_mask, green_mask,
                                        plane_radius_map)

VIDEO = r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4"
DATA = r"C:\codes\NERF_study\nerf_lab\data"
CROPS = [(70,600,1010),(0,570,1080),(60,560,1000)]
RES = 512

mo = json.load(open(DATA + r"\pos3_motion.json"))
K = np.array(mo["K"]); dist = np.array(mo["dist"])
axis = np.array(mo["axis"]); c = np.array(mo["c"])
rate = mo["rate"]


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
rows = []
for tt in [7.0]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * fps)))
    ok, f = cap.read()
    if not ok:
        continue
    psi = rate * tt
    R, t = board_pose(psi, mo)
    rad = plane_radius_map(f.shape[:2], R, t, K, dist, axis, c)
    keep, _ = build_mask(f, None, 1660, rad_map=rad)
    out = np.empty_like(f); out[:] = 255
    out[keep] = f[keep]
    vis = f.copy()
    tiles = []
    for (x0, y0, side) in CROPS:
        cv2.rectangle(vis, (x0, y0), (x0 + side, y0 + side), (0, 0, 255), 4)
        cv2.putText(vis, f"{x0},{y0},{side}", (x0 + 10, max(y0 - 15, 40)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        crop = out[y0:y0 + side, x0:x0 + side]
        tiles.append(cv2.resize(crop, (480, 480), interpolation=cv2.INTER_AREA))
    vis = cv2.resize(vis, (int(1080 * 0.45), int(1920 * 0.45)))
    h = vis.shape[0]
    tiles = [cv2.resize(t, (h, h)) for t in tiles]
    rows.append(np.concatenate([vis] + tiles, 1))
cap.release()
if rows:
    cv2.imwrite(r"C:\codes\NERF_study\_frames\crop_preview.png", np.concatenate(rows, 1))
    print("wrote _frames/crop_preview.png", np.concatenate(rows, 1).shape)
