"""Export a nerf_lab dataset to widely used formats.

Currently emits the **Nerfstudio** layout (``transforms.json`` + images + masks),
which is also what most 3DGS / NeRF tooling accepts:

    nerfstudio:  transforms.json, images/, masks/
    also writes a plain-text COLMAP model (cameras.txt / images.txt) for tools
    that expect COLMAP instead of nerfstudio.

Camera convention: nerf_lab stores OpenCV c2w (x right, y down, z forward);
nerfstudio/Blender expect OpenGL (x right, y **up**, z **back**), so the y and z
columns of the rotation are negated on export.

    python tools/export_dataset.py --data nerf_lab/data/real_pos3b \
        --out exports/pos3b_nerfstudio --format both
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile

import numpy as np


def convert_c2w_opencv_to_opengl(c2w):
    m = np.array(c2w, dtype=float).copy()
    m[:3, 1] *= -1.0          # y axis down -> up
    m[:3, 2] *= -1.0          # z axis forward -> backward
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", default="both", choices=["nerfstudio", "colmap", "both"])
    ap.add_argument("--zip", default="", help="optional .zip next to the output dir")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    out = args.out
    os.makedirs(out, exist_ok=True)

    # ---------------------------------------------------------------- images
    n = 0
    for sub in ("images", "masks"):
        src = os.path.join(args.data, sub)
        dst = os.path.join(out, sub)
        os.makedirs(dst, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if f.endswith(".png"):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
                n += 1
    print(f"[export] copied {n} files (images + masks)")

    frames = []
    frames_cv = []
    for fr in meta["frames"]:
        frames_cv.append(np.array(fr["c2w"], dtype=float))
        item = {
            "file_path": fr["file"],
            "transform_matrix": convert_c2w_opencv_to_opengl(fr["c2w"]).tolist(),
            "split": fr["split"],
        }
        if fr.get("mask"):
            item["mask_path"] = fr["mask"]
        frames.append(item)

    tf = {
        "camera_model": "OPENCV",
        "fl_x": meta["fx"], "fl_y": meta["fy"],
        "cx": meta["cx"], "cy": meta["cy"],
        "w": meta["width"], "h": meta["height"],
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
    }
    with open(os.path.join(out, "transforms.json"), "w", encoding="utf-8") as fh:
        json.dump(tf, fh, indent=1)
    print(f"[export] transforms.json: {len(frames)} frames, "
          f"{meta['width']}x{meta['height']}, fx={meta['fx']:.1f}")

    # ---------------------------------------------------------------- colmap
    if args.format in ("colmap", "both"):
        cd = os.path.join(out, "colmap")
        os.makedirs(cd, exist_ok=True)
        with open(os.path.join(cd, "cameras.txt"), "w") as fh:
            fh.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            fh.write(f"1 OPENCV {meta['width']} {meta['height']} "
                     f"{meta['fx']:.6f} {meta['fy']:.6f} {meta['cx']:.6f} {meta['cy']:.6f} "
                     f"0 0 0 0\n")
        with open(os.path.join(cd, "images.txt"), "w") as fh:
            fh.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            for i, fr in enumerate(frames, start=1):
                # COLMAP uses the OpenCV convention, so invert the *original*
                # c2w (not the OpenGL one written to transforms.json)
                w2c = np.linalg.inv(frames_cv[i - 1])[:3]
                # rotation matrix -> quaternion (Hamilton, w first)
                R = w2c[:3, :3]; t = w2c[:3, 3]
                tr = np.trace(R)
                if tr > 0:
                    s = np.sqrt(tr + 1.0) * 2
                    qw = 0.25 * s; qx = (R[2, 1] - R[1, 2]) / s
                    qy = (R[0, 2] - R[2, 0]) / s; qz = (R[1, 0] - R[0, 1]) / s
                else:
                    i3 = int(np.argmax(np.diag(R)))
                    if i3 == 0:
                        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
                        qw = (R[2, 1] - R[1, 2]) / s; qx = 0.25 * s
                        qy = (R[0, 1] + R[1, 0]) / s; qz = (R[0, 2] + R[2, 0]) / s
                    elif i3 == 1:
                        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
                        qw = (R[0, 2] - R[2, 0]) / s; qx = (R[0, 1] + R[1, 0]) / s
                        qy = 0.25 * s; qz = (R[1, 2] + R[2, 1]) / s
                    else:
                        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
                        qw = (R[1, 0] - R[0, 1]) / s; qx = (R[0, 2] + R[2, 0]) / s
                        qy = (R[1, 2] + R[2, 1]) / s; qz = 0.25 * s
                fh.write(f"{i} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
                         f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 {os.path.basename(fr['file_path'])}\n\n")
        print(f"[export] colmap/cameras.txt + colmap/images.txt ({len(frames)} poses)")

    # ---------------------------------------------------------------- readme
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            "turntable figurine dataset (real capture, green screen + checkerboard)\n"
            "=====================================================================\n\n"
            f"{len(frames)} views, {meta['width']}x{meta['height']} px, "
            f"unit = metre, world +Z points AWAY from the camera\n"
            f"(the turntable normal is -Z).\n\n"
            f"intrinsics: fx={meta['fx']:.4f} fy={meta['fy']:.4f} "
            f"cx={meta['cx']:.4f} cy={meta['cy']:.4f} (no distortion)\n"
            f"background: white (1,1,1); masks are 0/255 foreground.\n"
            f"test split: {sum(1 for f in frames if f['split'] == 'test')} views "
            f"(every 7th), rest train.\n\n"
            "nerfstudio/ : transforms.json + images/ + masks/\n"
            "   transform_matrix is camera-to-world in the OpenGL convention\n"
            "   (x right, y up, z backward), as nerfstudio/gsplat/nerfview expect.\n"
            "colmap/ : cameras.txt + images.txt (PINHOLE-equivalent OPENCV, no dist)\n"
            "   image names refer to the images/ files (same 0-255 range).\n\n"
            "geometry: the object sits on a 14 cm turntable; the plate plane is\n"
            "z=0 and the rotation axis passes through (x,y)=(0.0283,0.0304) m\n"
            "with radius 7 cm. The object fits inside a cylinder r<7.5 cm,\n"
            "0 <= height <= 15 cm. That is the only region with non-zero density\n"
            "in the trained models.\n"
        )
    print(f"[export] README.txt")

    if args.zip:
        os.makedirs(os.path.dirname(os.path.abspath(args.zip)) or ".", exist_ok=True)
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(out):
                for f in files:
                    p = os.path.join(root, f)
                    zf.write(p, os.path.relpath(p, out))
        print(f"[export] {args.zip} ({os.path.getsize(args.zip)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
