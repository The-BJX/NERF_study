"""Train 3D Gaussian Splatting on the rendered sword dataset.

    python -m gaussian_splatting.train --data data/sword --out runs/3dgs

This is the full 3DGS recipe (Kerbl et al. 2023) with a pure-PyTorch
rasteriser: SH colours, anisotropic Gaussians, adaptive density control,
opacity reset, L1 + D-SSIM loss.  It needs no compilation step, which makes it
the safest of the three to get running on a fresh CUDA 13 box.

Speed tips
----------
* ``--downscale 2`` (256x256) is ~3x faster and still looks good;
* ``--max-gaussians 120000`` keeps the pure-PyTorch rasteriser's memory in check;
* if you install ``gsplat``, see README.md for the 20-line swap.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.data import load_points, load_scene, write_png
from common.torch_utils import (TBLogger, psnr, save_ckpt, seed_everything, ssim)
from gaussian_splatting.gaussian import (PARAMS, init_from_points,
                                         transfer_optimizer_state)
from gaussian_splatting.rasterizer import render_gaussians as render_gaussians_native
from gaussian_splatting.gsplat_backend import render_gaussians_gsplat
from common.sky import sky_color


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="data/sword")
    p.add_argument("--out", default="runs/3dgs")
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--max-gaussians", type=int, default=200000)
    p.add_argument("--init-points", type=int, default=60000)
    p.add_argument("--sky", action="store_true",
                   help="composite the analytic textured sky on background rays")
    p.add_argument("--backend", choices=["native", "gsplat"], default="native",
                   help="native = this repo's hand-written rasteriser, gsplat = compiled CUDA one")
    p.add_argument("--densify-start", type=int, default=500)
    p.add_argument("--densify-every", type=int, default=100)
    p.add_argument("--densify-until", type=int, default=15000)
    p.add_argument("--percent-dense", type=float, default=0.01)
    p.add_argument("--grad-threshold", type=float, default=2e-4)
    p.add_argument("--opacity-reset-every", type=int, default=3000)
    p.add_argument("--lr-xyz", type=float, default=1.6e-4, help="x scene_extent")
    p.add_argument("--lr-sh", type=float, default=2.5e-3)
    p.add_argument("--lr-opacity", type=float, default=5e-2)
    p.add_argument("--lr-scale", type=float, default=5e-3)
    p.add_argument("--lr-quat", type=float, default=1e-3)
    p.add_argument("--lambda-dssim", type=float, default=0.2)
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--max-per-tile", type=int, default=128)
    p.add_argument("--raster-chunk", type=int, default=32,
                   help="tiles per rasteriser chunk (memory/speed trade-off)")
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-images", type=int, default=6)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def build_optimizer(model, args, extent):
    groups = [
        {"params": [model.xyz], "lr": args.lr_xyz * extent, "name": "xyz"},
        {"params": [model.sh], "lr": args.lr_sh, "name": "sh"},
        {"params": [model.opacity], "lr": args.lr_opacity, "name": "opacity"},
        {"params": [model.log_scale], "lr": args.lr_scale, "name": "scale"},
        {"params": [model.quat], "lr": args.lr_quat, "name": "quat"},
    ]
    return torch.optim.Adam(groups, eps=1e-15)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.iters, args.downscale, args.init_points = 120, 8, 4000
        args.eval_every, args.save_every, args.log_every = 60, 60, 20
        args.densify_start, args.densify_until = 20, 60
        args.densify_every, args.opacity_reset_every = 20, 1000
        args.max_gaussians, args.raster_chunk = 20000, 4

    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scene = load_scene(args.data, downscale=args.downscale)
    train_idx = scene.indices("train")
    extent = float(2.0 * scene.radius)
    print(f"[data] {scene.name}: {len(train_idx)} train / "
          f"{len(scene.indices('test'))} test views, {scene.width}x{scene.height}, "
          f"scene extent {extent:.3f}, device={device}")

    render_gaussians = (render_gaussians_gsplat if args.backend == "gsplat"
                        else render_gaussians_native)
    sky = sky_color if args.sky else None
    _rg = render_gaussians

    def render_gaussians(model, c2w, K, height, width, **kw):
        if args.backend == "gsplat":
            kw["sky"] = sky
        return _rg(model, c2w, K, height, width, **kw)
    print(f"[backend] {args.backend}")
    pts, cols = load_points(args.data, args.init_points)
    model = init_from_points(pts, cols, extent, sh_degree=args.sh_degree,
                             seed=args.seed).to(device)
    print(f"[model] {model.n} Gaussians, SH degree {args.sh_degree}, "
          f"{model.n * (3 + 3 + 4 + 1 + model.n_coeffs * 3) * 4 / 1e6:.1f} MB params")

    opt = build_optimizer(model, args, extent)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    logger = TBLogger(os.path.join(args.out, "tb"), enabled=args.tensorboard)

    grad_accum = torch.zeros(model.n, device=device)
    metrics, t_start, timer = [], time.time(), time.time()
    for it in range(args.iters):
        # position lr decays to 1% until densification stops (as in the paper)
        if it < args.densify_until:
            frac = min(it / max(args.densify_until, 1), 1.0)
            opt.param_groups[0]["lr"] = args.lr_xyz * extent * (0.01 ** frac)

        fi = train_idx[torch.randint(len(train_idx), (1,)).item()]
        c2w = torch.tensor(scene.c2w[fi], device=device, dtype=torch.float32)
        gt = torch.tensor(scene.images[fi], device=device, dtype=torch.float32) / 255.0

        img, acc, proj = render_gaussians(
            model, c2w, K, scene.height, scene.width, bg=bg,
            tile=args.tile, max_per_tile=args.max_per_tile,
            chunk=args.raster_chunk, return_aux=True)
        proj["means2d"].retain_grad()

        l1 = F.l1_loss(img, gt)
        dssim = 1.0 - ssim(img, gt)
        loss = (1.0 - args.lambda_dssim) * l1 + args.lambda_dssim * dssim

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            if args.backend == "gsplat":
                # gsplat culls splats (behind camera / zero radius), so the
                # projected-means gradient has fewer rows than the model.  Use
                # the 3D position gradient instead and convert to the same
                # scale as a 2D pixel gradient:  g2d ~ g3d * f / z.
                g = model.xyz.grad
                if g is not None:
                    z_mean = float(torch.linalg.norm(c2w[:3, 3] - torch.as_tensor(scene.center, device=c2w.device, dtype=c2w.dtype)).mean())
                    scale = scene.fx / max(z_mean, 1e-3) / (0.5 * max(scene.height, scene.width))
                    grad_accum += g.norm(dim=-1) * scale
            else:
                g = proj["means2d"].grad
                if g is not None:
                    grad_accum += g.norm(dim=-1) / (0.5 * max(scene.height, scene.width))

        logger.step = it
        if (it + 1) % args.log_every == 0:
            dt = time.time() - timer
            timer = time.time()
            ips = args.log_every / dt
            print(f"[{it+1:6d}/{args.iters}] l1={l1.item():.4f} psnr={psnr(img, gt).item():.2f} "
                  f"n={model.n} {ips:.1f} it/s "
                  f"eta={(args.iters-it-1)/max(ips,1e-9)/60:.1f}min")
            logger.scalar("train/l1", l1.item(), it)
            logger.scalar("train/n_gaussians", model.n, it)

        if (args.densify_start <= it + 1 <= args.densify_until and
                (it + 1) % args.densify_every == 0):
            tensors, keep = model.densify_tensors(
                grad_accum, extent, percent_dense=args.percent_dense,
                grad_threshold=args.grad_threshold,
                max_gaussians=args.max_gaussians)
            n_old = model.n
            model.load_tensors(tensors)
            transfer_optimizer_state(opt, model,
                                     ("xyz", "sh", "opacity", "log_scale", "quat"),
                                     keep)
            grad_accum = torch.cat([grad_accum[keep],
                                    torch.zeros(model.n - int(keep.sum()), device=device)]) \
                if model.n > int(keep.sum()) else grad_accum[keep]
            print(f"[densify {it+1}] {n_old} -> {model.n} Gaussians")

        if args.eval_every > 0 and (it + 1) % args.eval_every == 0:
            t0 = time.time()
            ps, ss = [], []
            model.eval()
            with torch.no_grad():
                for i in scene.indices("test")[:args.eval_images]:
                    c2w_t = torch.tensor(scene.c2w[i], device=device, dtype=torch.float32)
                    gt_t = torch.tensor(scene.images[i], device=device,
                                        dtype=torch.float32) / 255.0
                    im, _ = render_gaussians(model, c2w_t, K, scene.height,
                                             scene.width, bg=bg, tile=args.tile,
                                             max_per_tile=args.max_per_tile,
                                             chunk=args.raster_chunk)
                    ps.append(psnr(im, gt_t).item())
                    ss.append(ssim(im, gt_t).item())
                    write_png(os.path.join(args.out, "renders",
                                           f"iter{it+1:06d}_test{i:04d}.png"),
                              im.clamp(0, 1).cpu().numpy())
            model.train()
            print(f"[eval {it+1}] PSNR={np.mean(ps):.2f} SSIM={np.mean(ss):.4f} "
                  f"({time.time()-t0:.1f}s)")
            logger.scalar("test/psnr", float(np.mean(ps)), it)
            logger.scalar("test/ssim", float(np.mean(ss)), it)
            metrics.append(dict(iter=it + 1, psnr=float(np.mean(ps)),
                                ssim=float(np.mean(ss)), n=model.n))
            with open(os.path.join(args.out, "metrics.json"), "w") as fh:
                json.dump(metrics, fh, indent=1)

        # Periodic opacity reset happens *after* the evaluation: right after a
        # reset every Gaussian sits at opacity 0.01, so evaluating there reports
        # a bogus ~17 dB and ruins the metrics curve.
        # never reset on the very last step: the final evaluation runs right
        # after the loop and a reset there reports a bogus ~9 dB
        if (args.opacity_reset_every > 0 and (it + 1) % args.opacity_reset_every == 0
                and it + 1 < args.iters):
            model.reset_opacity(0.01)
            print(f"[reset {it+1}] opacity -> 0.01")

        if args.save_every > 0 and (it + 1) % args.save_every == 0:
            save_ckpt(os.path.join(args.out, f"ckpt_{it+1:06d}.pt"),
                      model={k: getattr(model, k).detach().cpu() for k in
                             ("xyz", "log_scale", "quat", "opacity", "sh")},
                      sh_degree=args.sh_degree, iter=it + 1, args=vars(args))

    save_ckpt(os.path.join(args.out, "ckpt_last.pt"),
              model={k: getattr(model, k).detach().cpu() for k in
                     ("xyz", "log_scale", "quat", "opacity", "sh")},
              sh_degree=args.sh_degree, iter=args.iters, args=vars(args))

    ps, ss = [], []
    model.eval()
    with torch.no_grad():
        for i in scene.indices("test"):
            c2w_t = torch.tensor(scene.c2w[i], device=device, dtype=torch.float32)
            gt_t = torch.tensor(scene.images[i], device=device, dtype=torch.float32) / 255.0
            im, _ = render_gaussians(model, c2w_t, K, scene.height, scene.width, bg=bg,
                                     tile=args.tile, max_per_tile=args.max_per_tile,
                                     chunk=args.raster_chunk)
            ps.append(psnr(im, gt_t).item())
            ss.append(ssim(im, gt_t).item())
    print(f"[final] test PSNR={np.mean(ps):.2f} SSIM={np.mean(ss):.4f}, "
          f"{model.n} Gaussians, {time.time()-t_start:.0f}s")
    metrics.append(dict(iter=args.iters, psnr=float(np.mean(ps)),
                        ssim=float(np.mean(ss)), n=model.n, final=True))
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    logger.close()


if __name__ == "__main__":
    main()
