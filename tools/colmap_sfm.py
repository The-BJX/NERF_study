#!/usr/bin/env python
"""Run COLMAP (pycolmap) on a folder of masked views and export camera poses.

    python tools/colmap_sfm.py --images data/real_pos1/images --out data/real_pos1/colmap.json

The masked images contain only the figure + plate, so SfM recovers the *orbit*
around the object directly - a far more reliable pose source than the turntable
geometry, and it also refines the intrinsics.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/colmap_work")
    ap.add_argument("--camera-model", default="PINHOLE")
    ap.add_argument("--params", default="", help="fx,fy,cx,cy to fix intrinsics")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    import pycolmap
    print("pycolmap", pycolmap.__version__)

    if os.path.exists(args.work):
        shutil.rmtree(args.work)
    os.makedirs(args.work, exist_ok=True)
    db = os.path.join(args.work, "db.db")

    names = sorted(os.listdir(args.images))
    if args.max_images:
        names = names[:args.max_images]

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = args.camera_model
    if args.params:
        reader.camera_params = args.params
    ext = pycolmap.FeatureExtractionOptions()
    try:
        ext.sift.max_num_features = 8192
    except Exception:
        pass
    pycolmap.extract_features(db, args.images, image_names=names,
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    print("[sfm] features done")
    pycolmap.match_exhaustive(db)
    print("[sfm] matching done")
    opts = pycolmap.IncrementalPipelineOptions()
    try:
        opts.ba_refine_focal_length = False
        opts.ba_refine_principal_point = False
        opts.ba_refine_extra_params = False
    except Exception as exc:
        print("[sfm] could not disable intrinsics refinement:", exc)
    recs = pycolmap.incremental_mapping(db, args.images, args.work, opts)
    if not recs:
        print("no reconstruction", file=sys.stderr)
        return 1
    rec = max(recs.values(), key=lambda r: len(r.images))
    print(f"[sfm] {len(rec.images)}/{len(names)} images registered, "
          f"{len(rec.points3D)} points, mean reproj "
          f"{np.mean([p.error for p in rec.points3D.values()]):.2f}px")
    cam = next(iter(rec.cameras.values()))
    print(f"[sfm] camera {cam.model_name} {cam.width}x{cam.height} params={np.round(cam.params, 2)}")

    poses = {}
    for image_id, im in rec.images.items():
        c2w = np.eye(4)
        c2w[:3, :3] = np.asarray(im.cam_from_world().rotation.matrix())
        c2w[:3, 3] = np.asarray(im.cam_from_world().translation)
        c2w = np.linalg.inv(c2w)
        poses[im.name] = c2w.tolist()
    centers = np.array([np.asarray(p)[:3, 3] for p in poses.values()])
    print(f"[sfm] camera centres: mean {np.round(centers.mean(0), 3)} "
          f"std {np.round(centers.std(0), 3)} radius {np.linalg.norm(centers, axis=1).mean():.3f}")
    json.dump(dict(camera=dict(model=cam.model_name, width=cam.width,
                               height=cam.height, params=list(map(float, cam.params))),
                   poses=poses), open(args.out, "w"), indent=1)
    print(f"[sfm] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
