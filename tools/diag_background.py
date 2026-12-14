"""Measure how much density the model left in the *background*.

The sky prior works by penalising any accumulated opacity on rays that should see
only sky: with a textured background, a ray that hits density blends the texture
away.  So the quantity to report is, over background pixels only:

    mean acc          -> how opaque the empty space still is  (want ~0)
    mean |C - sky(d)| -> how far the render sits from the true background

A model trained on a flat white background can cheat with a white density shell;
its acc stays high even though PSNR looks fine.

    python tools/diag_background.py --data data/real_pos3b --ckpt runs/m_nosky_noprior/ckpt_last.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.data import load_scene                      # noqa: E402
from common.prior import CylinderPrior                  # noqa: E402
from common.sky import sky_color                        # noqa: E402
from common.torch_utils import rays_for_frame, sphere_clip  # noqa: E402
from common.volume import render_rays                   # noqa: E402
from scripts.render_orbit import build_model            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="ngp", choices=["nerf", "ngp"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-views", type=int, default=20)
    ap.add_argument("--sky", action="store_true")
    ap.add_argument("--cyl-centre", type=float, nargs=2, default=None)
    ap.add_argument("--cyl-radius", type=float, default=0.075)
    ap.add_argument("--cyl-z", type=float, nargs=2, default=[-0.12, 0.01])
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    scene = load_scene(args.data)
    meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, extra = build_model(args.impl, ckpt, scene, device)
    a = ckpt["args"]
    n_coarse = a.get("n_coarse", 64)
    n_imp = a.get("n_importance", a.get("n_fine", 0))

    prior = None
    if args.cyl_centre is not None:
        prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                              args.cyl_z[0], args.cyl_z[1])
    use_sky = args.sky or meta.get("bg_mode") == "sky"
    sky_fn = sky_color if use_sky else None
    bg = tuple(float(c) for c in meta.get("bg_color", [1, 1, 1]))

    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)

    accs, diffs, fg_accs = [], [], []
    chord_acc = {}          # chord length inside the prior -> acc samples
    torch.set_grad_enabled(False)   # inference only: keeping the graph OOMs
    idx = scene.indices(args.split)[:args.max_views]
    for i in idx:
        c2w = torch.tensor(scene.c2w[i], device=device, dtype=torch.float32)
        o, d = rays_for_frame(c2w, K, scene.height, scene.width)
        o, d = o.reshape(-1, 3), d.reshape(-1, 3)
        t0, t1 = sphere_clip(o, d, center, radius, scene.near, scene.far)
        if prior is not None:
            t0, t1 = prior.clip(o, d, t0, t1)
        rgb_parts, acc_parts = [], []
        for s in range(0, len(o), args.chunk):
            out = render_rays(model, o[s:s + args.chunk], d[s:s + args.chunk],
                              t0[s:s + args.chunk], t1[s:s + args.chunk],
                              n_coarse, n_imp, perturb=False, bg=bg,
                              model_fine=extra,
                              mask_fn=None if prior is None else prior.mask_fn,
                              sky=sky_fn)
            rgb_parts.append(out["rgb"])
            acc_parts.append(out["acc"])
        rgb = torch.cat(rgb_parts, 0)
        acc = torch.cat(acc_parts, 0).reshape(-1)
        if sky_fn is not None:
            ref = sky_fn(d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        else:
            ref = torch.tensor(bg, device=device, dtype=rgb.dtype)[None].expand_as(rgb)

        m = np.asarray(Image.open(os.path.join(args.data, meta["frames"][i]["mask"]))
                       .convert("L")).reshape(-1) > 127
        m = torch.as_tensor(m, device=device)
        bgsel = ~m
        if prior is not None:
            chord = (t1 - t0)
            for lo in np.arange(0.0, 0.16, 0.02):
                sel = bgsel & (chord >= lo) & (chord < lo + 0.02)
                if sel.sum() > 200:
                    chord_acc.setdefault(round(lo * 100), []).append(
                        acc[sel].mean().item())
        if bgsel.any():
            accs.append(acc[bgsel].mean().item())
            diffs.append((rgb[bgsel] - ref[bgsel]).abs().mean().item())
        if m.any():
            fg_accs.append(acc[m].mean().item())

    print(f"[bg] data={os.path.basename(args.data)} bg_mode={meta.get('bg_mode','color')} "
          f"prior={'yes' if prior is not None else 'no'} views={len(accs)}")
    print(f"[bg] background pixels : mean acc = {np.mean(accs):.4f}   "
          f"mean |C - true_bg| = {np.mean(diffs):.4f}")
    print(f"[bg] foreground pixels : mean acc = {np.mean(fg_accs):.4f}")
    if chord_acc:
        print("[bg] background acc vs ray chord inside the cylinder:")
        for k in sorted(chord_acc):
            print(f"       chord {k:3d}-{k+2:3d} cm : mean acc = {np.mean(chord_acc[k]):.4f}")


if __name__ == "__main__":
    main()
