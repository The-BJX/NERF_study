"""Diagnostic video: empty turntable with rim, fitted checkerboard and axis.

Uses the *measured* PnP poses of the board-only segment (49 s -> end), so every
frame is an independent check: the red 14 cm rim must sit on the plate's top
face, the green grid on the printed squares, and the yellow line is the fitted
rotation axis.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, r"C:\codes\NERF_study\nerf_lab")
from realcap.pos3_phase import board_grid_lines, project_lines

VIDEO = r"C:\codes\NERF_study\true_world_data\pos3_obj_and_blank_with_green.mp4"
DATA = r"C:\codes\NERF_study\nerf_lab\data"
OUT = r"C:\codes\NERF_study\_frames\rim_video"
FFMPEG = r"C:\ffmpeg-master-latest-win64-gpl-shared\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe"

mo = json.load(open(DATA + r"\pos3_motion.json"))
K = np.array(mo["K"]); dist = np.array(mo["dist"])
axis = np.array(mo["axis"]); c = np.array(mo["c"])
poses = np.load(DATA + r"\pos3_calib_poses.npz")
lines = board_grid_lines()
RADIUS = 0.07

T0, T1 = 49.5, 62.0            # 12.5 s of the empty-plate segment
CROP = (60, 830, 1000, 960)    # x, y, w, h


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
                                       np.sin(th)[:, None] * e2[None, :])


def proj(pts):
    uv, _ = cv2.projectPoints(np.asarray(pts, np.float64), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2)


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i0, i1 = int(T0 * fps), int(T1 * fps)
    x, y, w, h = CROP
    frames = []
    for i in range(i0, i1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        k = int(np.argmin(np.abs(poses["time"] - i / fps)))
        R, t = poses["R"][k], poses["t"][k]
        v = f.copy()
        # plate rim
        pts = rim(R, t)
        if pts is not None:
            cv2.polylines(v, [proj(pts).astype(np.int32)], True, (0, 0, 255), 3)
        # board grid
        for p0, p1 in project_lines(lines, R, t, K, dist):
            cv2.line(v, tuple(np.int32(p0)), tuple(np.int32(p1)), (0, 255, 0), 2)
        # rotation axis
        seg = proj(np.stack([c - 0.12 * axis, c + 0.18 * axis]))
        cv2.line(v, tuple(np.int32(seg[0])), tuple(np.int32(seg[1])), (0, 255, 255), 3)
        cv2.drawMarker(v, tuple(np.int32(proj(c[None, :])[0])), (255, 0, 255),
                       cv2.MARKER_CROSS, 34, 3)
        cv2.putText(v, f"t={i/fps:5.1f}s  red=14cm rim  green=board  yellow=axis  magenta=axis pt",
                    (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
        frames.append(cv2.resize(v[y:y + h, x:x + w], (500, 480)))
    cap.release()
    print(f"{len(frames)} frames")
    if not frames:
        return
    out_mp4 = r"C:\codes\NERF_study\_frames\rim_check.mp4"
    p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-s", f"{frames[0].shape[1]}x{frames[0].shape[0]}",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-crf", "20", out_mp4], stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()
    print("wrote", out_mp4, os.path.getsize(out_mp4) // 1024, "KB")
    # also a contact sheet
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    cv2.imwrite(r"C:\codes\NERF_study\_frames\rim_sheet.png",
                np.concatenate([frames[i] for i in idx], 1))


if __name__ == "__main__":
    main()
