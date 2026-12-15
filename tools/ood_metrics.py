"""Quantitative out-of-distribution (elevation) metrics, without ground truth.

The capture only covers a narrow elevation band, so there are no reference images
at polar angles.  What we *do* know analytically:

  * the visual hull (points3d.npz) bounds the object - any pixel whose ray does
    not hit the hull must be background;
  * the background itself is the analytic sky (or a flat colour).

So for every novel view we can score:

  leak_acc    mean accumulated opacity outside the hull projection   (want ~0)
  leak_sky    mean |C - true_bg|       outside the hull projection   (want ~0)
  hull_acc    fraction of hull pixels with acc > 0.5                 (object present)
  iou         IoU( acc>0.5 , hull )                                  (shape agrees)
  xview       mean |C_a - warp(C_b -> a)| using rendered depth       (consistency)

The same function also runs on the *in-distribution* test views, which gives the
reference value for a model that has actually seen that elevation.

    python tools/ood_metrics.py --data data/real_pos3b_sky \
        --ckpt runs/long_sky_prior/ckpt_last.pt --sky --prior --tag 60k_sky_prior
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch

from common.data import load_scene, write_png
from common.prior import CylinderPrior
from common.sky import sky_color
from common.torch_utils import rays_for_frame, sphere_clip
from common.volume import render_rays
from scripts.render_orbit import build_model


def look_at(eye, target, up_hint=np.array([0.0, 0.0, -1.0])):
    z = target - eye
    z /= np.linalg.norm(z)
    if abs(float(z @ up_hint)) > 0.999:
        up_hint = np.array([1.0, 0.0, 0.0])
    y = -up_hint
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def render(model, extra, c2w, K, scene, prior, sky, device, n_coarse, n_imp, impl="ngp"):
    if impl == "3dgs":
        from gaussian_splatting.gsplat_backend import render_gaussians_gsplat
        Kt_ = torch.tensor(scene.K, device=device, dtype=torch.float32)
        rgb, acc = render_gaussians_gsplat(
            model, torch.tensor(c2w, device=device, dtype=torch.float32),
            Kt_, scene.height, scene.width,
            bg=tuple(float(c) for c in scene.bg_color), sky=sky)
        return rgb, acc.reshape(scene.height, scene.width), \
               torch.zeros(scene.height, scene.width, device=device)
    Kt = torch.tensor(scene.K, device=device, dtype=torch.float32)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    o, d = rays_for_frame(torch.tensor(c2w, device=device, dtype=torch.float32), Kt,
                          scene.height, scene.width)
    o, d = o.reshape(-1, 3), d.reshape(-1, 3)
    t0, t1 = sphere_clip(o, d, center, radius, scene.near, scene.far)
    if prior is not None:
        t0, t1 = prior.clip(o, d, t0, t1)
    outs = []
    for s in range(0, len(o), 16384):
        outs.append(render_rays(model, o[s:s + 16384], d[s:s + 16384],
                                t0[s:s + 16384], t1[s:s + 16384],
                                n_coarse, n_imp, perturb=False, bg=bg,
                                model_fine=extra,
                                mask_fn=None if prior is None else prior.mask_fn,
                                sky=sky))
    rgb = torch.cat([o["rgb"] for o in outs]).reshape(scene.height, scene.width, 3)
    acc = torch.cat([o["acc"] for o in outs]).reshape(scene.height, scene.width)
    depth = torch.cat([o["depth"] for o in outs]).reshape(scene.height, scene.width)
    return rgb, acc, depth


def hull_projection(pts, c2w, K, scene):
    Xc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
    ok = Xc[:, 2] > 1e-4
    uv = Xc[ok] @ K.T
    u = uv[:, 0] / uv[:, 2]
    v = uv[:, 1] / uv[:, 2]
    m = np.zeros((scene.height, scene.width), np.uint8)
    sel = (u >= 0) & (u < scene.width - 1) & (v >= 0) & (v < scene.height - 1)
    m[v[sel].astype(int), u[sel].astype(int)] = 1
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--impl", default="ngp", choices=["nerf", "ngp", "3dgs"])
    ap.add_argument("--sky", action="store_true")
    ap.add_argument("--prior", action="store_true")
    ap.add_argument("--cyl-centre", type=float, nargs=2, default=[0.0283, 0.0304])
    ap.add_argument("--cyl-radius", type=float, default=0.075)
    ap.add_argument("--cyl-z", type=float, nargs=2, default=[-0.12, 0.01])
    ap.add_argument("--elev-from", type=float, default=60.0)
    ap.add_argument("--elev-to", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--radius", type=float, default=0.28)
    ap.add_argument("--target", type=float, nargs=3, default=[0.0, 0.040, -0.050])
    ap.add_argument("--indist", type=int, default=6, help="how many test views to score")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    scene = load_scene(args.data)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, extra = build_model(args.impl, ckpt, scene, device)
    a = ckpt["args"]
    n_coarse = a.get("n_coarse", 48)
    n_imp = a.get("n_importance", a.get("n_fine", 0))
    prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                          args.cyl_z[0], args.cyl_z[1]) if args.prior else None
    sky = sky_color if args.sky else None
    bg = tuple(float(c) for c in scene.bg_color)
    K = np.array(scene.K)
    pts = np.load(os.path.join(args.data, "points3d.npz"))["points"].astype(np.float64)
    target = np.array(args.target)
    torch.set_grad_enabled(False)

    def score(view_rgb, view_acc, hull_mask, d_dirs):
        leak = ~hull_mask
        leak_acc = float(view_acc[leak].mean()) if leak.any() else 0.0
        if sky is not None:
            ref = sky_color(torch.as_tensor(d_dirs.reshape(-1, 3), dtype=torch.float32)
                            .to(device)).reshape(scene.height, scene.width, 3).cpu().numpy()
            leak_sky = float(np.abs(view_rgb - ref)[leak].mean())
        else:
            leak_sky = float(np.abs(view_rgb - np.array(bg)[None, None, :])[leak].mean())
        solid = view_acc.cpu().numpy() > 0.5
        hull_acc = float(solid[hull_mask].mean()) if hull_mask.any() else 0.0
        inter = (solid & hull_mask).sum()
        union = (solid | hull_mask).sum()
        iou = float(inter / union) if union else 0.0
        return leak_acc, leak_sky, hull_acc, iou

    # ---------------------------------------------------------------- in-distribution
    indist = []
    for i in scene.indices("test")[:args.indist]:
        c2w = np.array(scene.c2w[i])
        rgb, acc, _ = render(model, extra, c2w, K, scene, prior, sky, device, n_coarse, n_imp, args.impl)
        o, d = rays_for_frame(torch.tensor(c2w, device=device, dtype=torch.float32),
                              torch.tensor(scene.K, device=device, dtype=torch.float32),
                              scene.height, scene.width)
        d = d.reshape(-1, 3) / d.reshape(-1, 3).norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hull = hull_projection(pts, c2w, K, scene)
        indist.append(score(rgb.cpu().numpy(), acc, hull, d.cpu().numpy()))

    # ---------------------------------------------------------------- polar (OOD)
    ood = []
    views, depths, c2ws = [], [], []
    for f in range(args.frames):
        u = f / max(args.frames - 1, 1)
        elev = np.deg2rad(args.elev_from + (args.elev_to - args.elev_from) * u)
        eye = target + args.radius * np.array([np.cos(elev), 0.0, -np.sin(elev)])
        c2w = look_at(eye, target)
        rgb, acc, depth = render(model, extra, c2w, K, scene, prior, sky, device, n_coarse, n_imp, args.impl)
        o, d = rays_for_frame(torch.tensor(c2w, device=device, dtype=torch.float32),
                              torch.tensor(scene.K, device=device, dtype=torch.float32),
                              scene.height, scene.width)
        d = d.reshape(-1, 3) / d.reshape(-1, 3).norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hull = hull_projection(pts, c2w, K, scene)
        ood.append(score(rgb.cpu().numpy(), acc, hull, d.cpu().numpy()))
        views.append(rgb.cpu().numpy())
        depths.append(depth.cpu().numpy())
        c2ws.append(c2w)

    # ------------------------------------------------------------ cross-view consistency
    # warp each OOD render into its left neighbour using the rendered depth
    xview = []
    Kf = np.array(scene.K)
    Kinv = np.linalg.inv(Kf)
    uu, vv = np.meshgrid(np.arange(scene.width) + 0.5, np.arange(scene.height) + 0.5)
    for f in range(1, len(views)):
        dpt = depths[f - 1]
        m = dpt > 1e-4
        if int(m.sum()) < 1000:
            continue
        pix = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], 0)
        dirs = Kinv @ pix
        P = (c2ws[f - 1][:3, 3][:, None]
             + c2ws[f - 1][:3, :3] @ (dirs * dpt[m][None]))
        Xc = c2ws[f][:3, :3].T @ (P - c2ws[f][:3, 3][:, None])
        uv2 = Kf @ Xc
        u2, v2 = uv2[0] / uv2[2], uv2[1] / uv2[2]
        inside = ((u2 >= 1) & (u2 < scene.width - 2)
                  & (v2 >= 1) & (v2 < scene.height - 2))
        if int(inside.sum()) < 1000:
            continue
        # numpy bilinear sample (cv2.remap rejects index arrays > 32767 entries)
        xi, yi = u2[inside], v2[inside]
        x0 = np.floor(xi).astype(int); y0 = np.floor(yi).astype(int)
        fx = (xi - x0)[:, None]; fy = (yi - y0)[:, None]
        img = views[f]
        c00 = img[y0, x0]; c10 = img[y0, x0 + 1]
        c01 = img[y0 + 1, x0]; c11 = img[y0 + 1, x0 + 1]
        sampled = (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy)
                   + c01 * (1 - fx) * fy + c11 * fx * fy)
        ref = views[f - 1][m][inside]
        xview.append(float(np.abs(sampled - ref).mean()))

    def report(name, arr):
        arr = np.array(arr)
        print(f"[ood] {name:14s} leak_acc={arr[:,0].mean():.4f}  leak_sky={arr[:,1].mean():.4f}  "
              f"hull_acc={arr[:,2].mean():.3f}  iou={arr[:,3].mean():.3f}")

    print(f"[ood] tag={args.tag}  impl={args.impl}  sky={args.sky}  prior={args.prior}")
    report("in-dist", indist)
    report("polar(60->5)", ood)
    if xview:
        print(f"[ood] cross-view consistency: {np.mean(xview):.4f} (mean |C - warp|)")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        np.savez(os.path.join(args.out, f"ood_{args.tag}.npz"),
                 indist=np.array(indist), ood=np.array(ood))


if __name__ == "__main__":
    main()
