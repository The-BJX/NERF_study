#!/usr/bin/env python
"""Build the comparison figure + metrics table from finished runs.

    python tools/make_report.py --root runs --out nerf_lab/docs/compare.png

Expects the layout produced by the training scripts::

    runs/<impl>/metrics.json
    runs/<impl>/renders/iter000500_test0000.png ...

The figure is 4 rows (test views) x 4 columns (GT, NeRF, Instant-NGP, 3DGS).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw

IMPLS = [("nerf", "vanilla NeRF"), ("ngp", "Instant-NGP"), ("3dgs", "3DGS")]
TILE = 256


def final_metric(run_dir: str):
    path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    if not rows:
        return None
    final = [r for r in rows if r.get("final")] or rows
    return final[-1]


def render_for(run_dir: str, test_idx: int):
    files = sorted(glob.glob(os.path.join(run_dir, "renders", f"iter*_test{test_idx:04d}.png")))
    return files[-1] if files else None


def label(img: Image.Image, text: str, sub: str = ""):
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 20], fill=(0, 0, 0))
    draw.text((6, 3), text, fill=(255, 255, 255))
    if sub:
        draw.text((6, img.height - 16), sub, fill=(255, 255, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--data", default="nerf_lab/data/sword")
    ap.add_argument("--out", default="nerf_lab/docs/compare.png")
    ap.add_argument("--views", type=int, default=4)
    args = ap.parse_args()

    rows = []
    for impl, _ in IMPLS:
        m = final_metric(os.path.join(args.root, impl))
        rows.append((impl, m))
    print("| method | PSNR | SSIM | iters | gaussians |")
    print("| --- | --- | --- | --- | --- |")
    for impl, m in rows:
        if m is None:
            print(f"| {impl} | - | - | - | - |")
            continue
        print(f"| {impl} | {m.get('psnr', 0):.2f} | {m.get('ssim', 0):.4f} | "
              f"{m.get('iter', '-')} | {m.get('n', '-')} |")

    # figure
    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    # the scene index is the position in meta["frames"]; the file name only
    # carries the split-local index (images/test_0000.png == scene frame 180)
    test_frames = [(i, f) for i, f in enumerate(meta["frames"])
                   if f["split"] == "test"][: args.views]
    if not test_frames:
        return
    tiles = []
    for idx, f in test_frames:
        row = [Image.open(os.path.join(args.data, f["file"])).convert("RGB")
               .resize((TILE, TILE), Image.LANCZOS)]
        row[0] = label(row[0], "ground truth", f"test {idx}")
        for impl, name in IMPLS:
            rp = render_for(os.path.join(args.root, impl), idx)
            m = final_metric(os.path.join(args.root, impl))
            sub = f"PSNR {m['psnr']:.2f}" if m else ""
            if rp:
                im = Image.open(rp).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
            else:
                im = Image.new("RGB", (TILE, TILE), (40, 40, 40))
            row.append(label(im, name, sub))
        tiles.append(np.concatenate([np.asarray(t) for t in row], 1))
    sheet = np.concatenate(tiles, 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Image.fromarray(sheet).save(args.out)
    print(f"\nwrote {args.out}  ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
