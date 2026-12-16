"""Build the new two-view real dataset from ``true_world_data/new_data.mp4``.

Confirmed preprocessing (see data/new_capture_preprocess_notes.md):
  * pad 72 px white on the LEFT of the original 1080x1920 frame -> 1152x1920
  * crop (0, 350, 1152, 1380) -> 576x690 (exact 0.5 scale)
  * mask: realcap.newcap_mask.build_mask_v2
  * camera poses: per-view turntable calibration (new_geom.json) + dense
    per-frame phase track (new_phase_frames.npz, Savitzky-Golay smoothed)
  * world = the checkerboard frame of view 1.  View 2's board coordinate frame
    differs by a 90-deg symmetry about the board centre; the visual-hull test
    chose rot270 (largest coherent hull among the four proper rotations), so
    its c2w is left-multiplied by S_rot270 about (0.03, 0.03, 0).

Sampling: 140 uniformly spaced turntable angles per camera = 280 views
(70 per camera are test views: every 7th within each camera).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from realcap.newcap_mask import build_mask_v2
from common.sky import sky_image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "nerf_lab" / "data"
VIDEO = ROOT / "true_world_data" / "new_data.mp4"

K_ORIG = np.array([[1693.6, 0.0, 540.0], [0.0, 1693.6, 960.0], [0.0, 0.0, 1.0]])
DIST = np.zeros(5)
PAD_LEFT = 72
CANVAS_W = 1080 + PAD_LEFT
Y0, CH = 350, 1380
OUT_W, OUT_H = 576, 690
SX = OUT_W / CANVAS_W
SY = OUT_H / CH
K_OUT = np.array([[K_ORIG[0, 0] * SX, 0, (K_ORIG[0, 2] + PAD_LEFT) * SX],
                  [0, K_ORIG[1, 1] * SY, (K_ORIG[1, 2] - Y0) * SY],
                  [0, 0, 1.0]])
K_CANVAS = K_ORIG.copy()
K_CANVAS[0, 2] += PAD_LEFT
SYM_CENTRE = np.array([0.03, 0.03, 0.0])   # geometric centre of the 5x5-square board


def rot_about_z(deg, centre):
    a = np.deg2rad(deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    S = np.eye(4)
    S[:3, :3] = Rz
    S[:3, 3] = centre - Rz @ centre
    return S


# view2 board frame -> view1 board frame (selected by visual-hull consistency)
S_V2 = rot_about_z(270.0, SYM_CENTRE)
V2_ALIGN = "rot270 about board centre (0.03,0.03,0)"


def c2w_from_phase(m, deg):
    G = cv2.Rodrigues(np.array(m["axis"]) * np.deg2rad(deg))[0]
    R = G @ np.array(m["R_ref"])
    t = G @ np.array(m["t_ref_vec"]) + np.array(m["c"]) - G @ np.array(m["c"])
    M = np.eye(4)
    M[:3, :3] = R.T
    M[:3, 3] = -R.T @ t
    return M


def choose_views():
    """Return 140 (time_s, frame_idx, phase_deg) per camera on a uniform angle grid."""
    track = np.load(DATA / "new_phase_frames.npz")
    out = {}
    for lab, start_t in [("v1", 31.0), ("v2", 67.5)]:
        t = track[lab + "_t"].astype(np.float64)
        raw = track[lab + "_psi"].astype(np.float64)
        sm = savgol_filter(raw, 21, 2)
        i0 = int(np.argmin(np.abs(t - start_t)))
        phi0 = sm[i0]
        targets = phi0 + np.arange(140) * (360.0 / 140.0)
        tf = np.interp(targets, sm, t)
        fi = np.rint(tf * 30.0).astype(int)
        actual_t = fi / 30.0
        j = np.array([int(np.argmin(np.abs(t - a))) for a in actual_t])
        assert np.max(np.abs(t[j] - actual_t)) < 1e-5
        assert len(set(fi.tolist())) == 140, "duplicate frame in angular sampling"
        out[lab] = dict(frame=fi, time=actual_t, phase_deg=sm[j], target_deg=targets)
        print(f"[build] {lab}: t {actual_t[0]:.3f}..{actual_t[-1]:.3f}, "
              f"phase {sm[j][0]:.2f}..{sm[j][-1]:.2f} deg "
              f"({sm[j][-1]-sm[j][0]:.2f} deg), max angle-step err "
              f"{np.abs(sm[j] - targets).max():.3f} deg")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "real_newcap"))
    ap.add_argument("--sky-out", default=str(DATA / "real_newcap_sky"))
    ap.add_argument("--no-sky", action="store_true")
    ap.add_argument("--no-white", action="store_true")
    args = ap.parse_args()

    geom = json.load(open(DATA / "new_geom.json", encoding="utf-8"))
    views = choose_views()
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert abs(fps - 30.0) < 1e-6

    outdirs = {}
    if not args.no_white:
        outdirs["white"] = Path(args.out)
    if not args.no_sky:
        outdirs["sky"] = Path(args.sky_out)
    for kind, od in outdirs.items():
        (od / "images").mkdir(parents=True, exist_ok=True)
        (od / "masks").mkdir(parents=True, exist_ok=True)

    # build per-camera frame descriptors in a fixed order: all v1 then all v2
    entries = []
    for lab in ["v1", "v2"]:
        m = geom[lab]
        for k in range(140):
            fi = int(views[lab]["frame"][k])
            phase = float(views[lab]["phase_deg"][k])
            c2w = c2w_from_phase(m, phase)
            if lab == "v2":
                c2w = S_V2 @ c2w
            entries.append(dict(view=lab, group_index=k, frame=fi,
                                time=float(views[lab]["time"][k]), phase=phase,
                                c2w=c2w, split="test" if k % 7 == 0 else "train"))

    # sequential read: frame indices are requested in increasing order per view
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cur = -1
    frames = {}
    needed = {e["frame"] for e in entries}
    while cur < max(needed):
        ok, f = cap.read()
        cur += 1
        if not ok:
            break
        if cur in needed:
            frames[cur] = f
    cap.release()
    print(f"[build] decoded {len(frames)} needed frames of {len(needed)}")

    meta_frames = {"white": [], "sky": []}
    for n, e in enumerate(entries):
        f = frames[e["frame"]]
        m = geom[e["view"]]
        keep, info = build_mask_v2(f, np.array(m["R_ref"]), np.array(m["t_ref_vec"]),
                                   K_ORIG, DIST, np.array(m["axis"]), np.array(m["c"]))
        # padded canvas (white padding outside the original frame)
        fpad = np.full((f.shape[0], CANVAS_W, 3), 255, np.uint8)
        fpad[:, PAD_LEFT:] = f
        kpad = np.zeros((f.shape[0], CANVAS_W), bool)
        kpad[:, PAD_LEFT:] = keep
        # white composite -> crop -> 0.5x
        tmp = fpad.copy(); tmp[~kpad] = 255
        imgw = cv2.resize(tmp[Y0:Y0 + CH, :], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        mm = cv2.resize(kpad[Y0:Y0 + CH, :].astype(np.uint8), (OUT_W, OUT_H),
                        interpolation=cv2.INTER_NEAREST) > 0
        if "white" in outdirs:
            cv2.imwrite(str(outdirs["white"] / "images" / f"view_{n:04d}.png"), imgw)
            cv2.imwrite(str(outdirs["white"] / "masks" / f"view_{n:04d}.png"), (mm * 255).astype(np.uint8))
        if "sky" in outdirs:
            sky = sky_image(f.shape[0], CANVAS_W, e["c2w"], K_CANVAS)
            sk = np.clip(sky, 0, 1)[:, :, ::-1] * 255.0
            tmps = fpad.copy()
            tmps[~kpad] = sk[~kpad].astype(np.uint8)
            imgs = cv2.resize(tmps[Y0:Y0 + CH, :], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(outdirs["sky"] / "images" / f"view_{n:04d}.png"), imgs)
            cv2.imwrite(str(outdirs["sky"] / "masks" / f"view_{n:04d}.png"), (mm * 255).astype(np.uint8))
        for kind in meta_frames:
            meta_frames[kind].append(dict(
                file=f"images/view_{n:04d}.png", mask=f"masks/view_{n:04d}.png",
                split=e["split"], c2w=e["c2w"].tolist(), view=e["view"],
                time_s=round(e["time"], 5), phase_deg=round(e["phase"], 4)))
        if (n + 1) % 20 == 0:
            print(f"[build] {n+1}/{len(entries)} written")

    common_meta = dict(
        format="nerf_lab/1", convention="opencv_c2w",
        note="new_data.mp4 two-camera green-screen turntable; world = view1 board frame "
             "(z points down from camera, up = -z); 72px white pad on the left; view2 c2w aligned by "
             + V2_ALIGN,
        width=OUT_W, height=OUT_H, fx=float(K_OUT[0, 0]), fy=float(K_OUT[1, 1]),
        cx=float(K_OUT[0, 2]), cy=float(K_OUT[1, 2]), near=0.05, far=1.2,
        bg_color=[1.0, 1.0, 1.0],
        bounds_min=[-0.07, -0.07, -0.17], bounds_max=[0.13, 0.13, 0.02],
        calib=dict(fps=fps, pad_left=PAD_LEFT, canvas=[CANVAS_W, 1920],
                   crop=[0, Y0, CANVAS_W, CH], views=140, per_view=140, total=280,
                   view2_align=V2_ALIGN,
                   v1=dict(rate_deg_s=float(np.degrees(geom["v1"]["rate"])),
                           axis=geom["v1"]["axis"], centre=geom["v1"]["c"]),
                   v2=dict(rate_deg_s=float(np.degrees(geom["v2"]["rate"])),
                           axis=geom["v2"]["axis"], centre=geom["v2"]["c"]),
                   source_video=str(VIDEO)))
    for kind, od in outdirs.items():
        meta = dict(common_meta)
        meta["name"] = od.name
        meta["frames"] = meta_frames[kind]
        with open(od / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        print(f"[build] wrote {od}  ({len(meta['frames'])} frames)")


if __name__ == "__main__":
    main()
