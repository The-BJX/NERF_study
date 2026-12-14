"""Build a NeRF-ready dataset from one real turntable video.

    python -m realcap.build_dataset --video ../true_world_data/obj1_pos1.mp4 \
        --blank ../true_world_data/blank_pos1.mp4 --out data/real_pos1 --views 140

  1. camera geometry from the *blank* video (label fully visible -> unbiased
     ellipse), rotation phase from the *object* video (label often occluded);
  2. per-pixel median of the blank video -> static background;
  3. object = |frame - background| > tau (figure + shadow + label), the plate is
     kept (it rotates with the object, hence consistent in the object frame),
     the room is replaced by a constant colour;
  4. crop to the object, resize, export in the same format as the sword data.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .calib import (DEFAULT_K, fit_turntable, label_centroid, label_extent,
                    median_background, object_mask, orbit, phase_offset,
                    pose_from_ellipse, project, soft_matte)


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def detect(frames, fps, every=2):
    t, xy, area = [], [], []
    for i in range(0, len(frames), every):
        c = label_centroid(frames[i])
        if c is None:
            continue
        t.append(i / fps)
        xy.append((c[0], c[1]))
        area.append(c[2])
    return np.array(t), np.array(xy), np.array(area)


def ellipse_mask(shape, C, a, b, shift=0.0, pad=3):
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(round(C[0])), int(round(C[1]))), (int(a), int(b)), 0, 0, 360, 255, -1)
    if shift:
        cv2.ellipse(m, (int(round(C[0])), int(round(C[1] + shift))),
                    (int(a), int(b)), 0, 0, 360, 255, -1)
    if pad:
        m = cv2.dilate(m, np.ones((pad * 2 + 1,) * 2, np.uint8))
    return m > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--blank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=140)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--bg-color", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    ap.add_argument("--thresh", type=float, default=20.0)
    ap.add_argument("--margin", type=float, default=1.12)
    ap.add_argument("--test-every", type=int, default=0)
    ap.add_argument("--all-test", action="store_true")
    ap.add_argument("--flip", action="store_true", help="reverse the rotation direction")
    args = ap.parse_args()

    K = dict(DEFAULT_K)
    blank_frames, bfps = read_frames(args.blank)
    t_b, xy_b, a_b = detect(blank_frames, bfps)
    med_b = np.median(a_b)
    kb = (a_b > 0.5 * med_b) & (a_b < 2.0 * med_b)
    geo_b = fit_turntable(t_b[kb], xy_b[kb])
    print(f"[geo] blank rms={geo_b['rms']:.2f}px C=({geo_b['C'][0]:.1f},{geo_b['C'][1]:.1f}) "
          f"a={geo_b['a']:.1f} b={geo_b['b']:.1f}")

    frames, fps = read_frames(args.video)
    t, xy, area = detect(frames, fps)
    med = np.median(area)
    keep = (area > 0.35 * med) & (area < 3.0 * med)
    # geometry (C, a, b) and omega come from the *blank* video: the label is
    # never occluded there, so the ellipse is unbiased.  The object video only
    # contributes the phase offset theta0 (from the frames where the label is
    # fully visible, plus a global check against the blank omega).
    M = geo_b["M"]
    C, a_lab, b_lab = geo_b["C"], geo_b["a"], geo_b["b"]
    c2w0, d, e = pose_from_ellipse(C, a_lab, b_lab, K)
    full = keep & (area > 0.6 * area[keep].max())
    ph = phase_offset(t[full], xy[full], C, M, geo_b["omega"])
    w = geo_b["omega"]
    ph2 = None
    try:
        from .calib import fit_phase
        ph2 = fit_phase(t[full], xy[full], C, M, w0=w)
        if ph2["rms"] < 8.0:
            w = ph2["omega"]
            ph = dict(theta0=ph2["theta0"], rms_deg=ph["rms_deg"], n=ph["n"])
    except Exception:
        pass
    print(f"[phase] obj: {full.sum()}/{keep.sum()} clean detections, "
          f"theta0={np.degrees(ph['theta0']):.1f}deg rms={ph['rms_deg']:.2f}deg")
    if ph2 is not None:
        print(f"[phase] free-omega check: omega={ph2['omega']:.5f} (blank {w:.5f}) "
              f"T={2*np.pi/abs(ph2['omega']):.2f}s rms={ph2['rms']:.2f}px")
    print(f"[pose] C=({C[0]:.1f},{C[1]:.1f}) a={a_lab:.1f} elev={np.degrees(e):.2f}deg dist={d:.2f}")

    ext = [label_extent(blank_frames[i], C) for i in range(0, len(blank_frames), 5)]
    ext = [v for v in ext if v]
    a_plate = float(np.median(ext))
    print(f"[geo] plate rim ~{a_plate:.1f}px ({a_plate/a_lab:.2f} x label radius)")

    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    uv, _ = project(np.stack([np.cos(th), 0 * th, np.sin(th)], 1), c2w0, K)
    print(f"[check] circle -> x[{uv[:,0].min():.0f},{uv[:,0].max():.0f}] "
          f"y[{uv[:,1].min():.0f},{uv[:,1].max():.0f}]")

    per_rev = 2 * np.pi / abs(w)
    idx = []
    for k in range(args.views):
        i = int(round((t[0] + k / args.views * per_rev) * fps))
        if 0 <= i < len(frames):
            idx.append(i)
    print(f"[views] {len(idx)} frames, {per_rev:.2f}s/rev, {360/args.views:.2f}deg step")

    bg = median_background(args.blank)
    pm = ellipse_mask(bg.shape, C, a_plate, a_plate * (b_lab / a_lab), shift=0.30 * a_lab)
    print(f"[bg] plate mask {pm.mean()*100:.1f}% of frame")

    masks = [object_mask(frames[i], bg, thresh=args.thresh, plate=pm) for i in idx]
    ys, xs = np.nonzero(np.any(masks, 0))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(min(max(x1 - x0, y1 - y0) * args.margin, min(bg.shape[:2])))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x0 = int(np.clip(cx - side // 2, 0, bg.shape[1] - side))
    y0 = int(np.clip(cy - side // 2, 0, bg.shape[0] - side))
    print(f"[crop] {side}x{side} at ({x0},{y0})")

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    mframes, cover = [], []
    for k, (i, m) in enumerate(zip(idx, masks)):
        frame = frames[i]
        comp, alpha = soft_matte(frame, bg, plate=pm, bg_color=tuple(args.bg_color))
        out = comp[y0:y0 + side, x0:x0 + side]
        mm = m[y0:y0 + side, x0:x0 + side]
        s = args.res / side
        out = cv2.resize(out, (args.res, args.res),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        msmall = cv2.resize(mm.astype(np.uint8), (args.res, args.res),
                            interpolation=cv2.INTER_NEAREST) > 0
        cv2.imwrite(os.path.join(args.out, f"images/view_{k:04d}.png"), out)
        cv2.imwrite(os.path.join(args.out, f"masks/view_{k:04d}.png"),
                    (msmall * 255).astype(np.uint8))
        theta = w * (i / fps) + ph["theta0"]
        if args.flip:
            theta = -theta
        split = "test" if (args.all_test or (args.test_every and k % args.test_every == 0)) \
            else "train"
        mframes.append(dict(file=f"images/view_{k:04d}.png",
                            mask=f"masks/view_{k:04d}.png", split=split,
                            c2w=orbit(c2w0, theta).tolist()))
        cover.append(float(msmall.mean()))

    meta = dict(
        format="nerf_lab/1", name=os.path.basename(args.out.rstrip("/\\")),
        convention="opencv_c2w",
        note="real turntable capture; world origin = plate centre on the top "
             "surface, +Y up, unit = yellow-label centroid radius (from the "
             "blank video, so both positions share the same unit)",
        width=args.res, height=args.res,
        fx=K["fx"] * s, fy=K["fy"] * s, cx=(K["cx"] - x0) * s, cy=(K["cy"] - y0) * s,
        near=max(0.5, d - 5.0), far=d + 5.0, bg_color=args.bg_color,
        bounds_min=[-3.0, -2.0, -3.0], bounds_max=[3.0, 4.0, 3.0],
        calib=dict(rms=geo_b["rms"], phase_rms=ph2["rms"] if ph2 else ph["rms_deg"], a=a_lab, b=b_lab,
                   a_plate=a_plate, elev_deg=float(np.degrees(e)), dist=d,
                   omega=w, theta0=ph["theta0"], C=[float(C[0]), float(C[1])],
                   fps=fps, crop=[x0, y0, side],
                   source_video=os.path.abspath(args.video),
                   source_blank=os.path.abspath(args.blank)),
        frames=mframes)
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[done] {args.out}: {len(mframes)} views {args.res}x{args.res}, "
          f"coverage {np.mean(cover)*100:.1f}%")


if __name__ == "__main__":
    main()
