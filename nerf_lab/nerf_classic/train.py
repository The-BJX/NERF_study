"""Train the vanilla NeRF baseline.

    python -m nerf_classic.train --data data/sword --out runs/nerf_classic

Everything is plain PyTorch (no CUDA extension), so it runs on any recent
PyTorch/CUDA combination, including CUDA 13.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from common.data import load_scene
from common.eval_utils import evaluate
from common.torch_utils import (AverageMeter, TBLogger, rays_for_frame,
                                sample_ray_pixels, save_ckpt, seed_everything,
                                sphere_clip)
from common.volume import render_rays
from common.prior import CylinderPrior
from common.sky import sky_color
from nerf_classic.model import build_nerf_pair


# --------------------------------------------------------------------------- args
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="data/sword")
    p.add_argument("--out", default="runs/nerf_classic")
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--iters", type=int, default=60000)
    p.add_argument("--batch", type=int, default=2048, help="rays per iteration")
    p.add_argument("--n-coarse", type=int, default=64)
    p.add_argument("--n-fine", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--pos-freqs", type=int, default=10)
    p.add_argument("--dir-freqs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-final", type=float, default=5e-5)
    p.add_argument("--no-clip", action="store_true",
                   help="do not clip rays to the scene bounding sphere")
    p.add_argument("--sky", action="store_true",
                   help="composite/train against the analytic textured sky (kills floaters)")
    p.add_argument("--cyl-centre", type=float, nargs=2, default=None,
                   help="x,y of the turntable axis in world coords (enables the cylinder prior)")
    p.add_argument("--cyl-radius", type=float, default=0.075)
    p.add_argument("--cyl-z", type=float, nargs=2, default=[-0.20, 0.02])
    p.add_argument("--fg-ratio", type=float, default=0.5,
                   help="fraction of each ray batch drawn from pixels inside the "
                        "object mask (0 = classic uniform sampling). The object "
                        "covers only ~4%% of a 512px frame; with uniform sampling "
                        "the 96%% background rays collapse the density field to "
                        "the empty-scene optimum and training stalls at ~13 dB.")
    p.add_argument("--eval-every", type=int, default=10000)
    p.add_argument("--eval-images", type=int, default=6)
    p.add_argument("--save-every", type=int, default=20000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--smoke", action="store_true",
                   help="tiny fast run used for unit tests")
    return p.parse_args(argv)


# ------------------------------------------------------------------------ helpers
def ray_batch(scene, c2w, K, sel, device):
    o, d = rays_for_frame(c2w, K, scene.height, scene.width)
    o = o.reshape(-1, 3)[sel]
    d = d.reshape(-1, 3)[sel]
    return o.to(device), d.to(device)


# ------------------------------------------------------------------------- train
def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.iters, args.downscale, args.batch = 200, 8, 256
        args.eval_every, args.save_every, args.log_every = 100, 100, 20
        args.n_coarse, args.n_fine = 32, 32
    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scene = load_scene(args.data, downscale=args.downscale)
    train_idx = scene.indices("train")
    print(f"[data] {scene.name}: {len(train_idx)} train / "
          f"{len(scene.indices('test'))} test views, {scene.width}x{scene.height}, "
          f"device={device}")

    coarse, fine = build_nerf_pair(args.pos_freqs, args.dir_freqs, args.hidden,
                                   args.layers)
    coarse.to(device); fine.to(device)
    params = list(coarse.parameters()) + list(fine.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-7)
    n_params = sum(p.numel() for p in params)
    print(f"[model] {n_params/1e6:.2f}M parameters")

    start_iter, best_psnr = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        coarse.load_state_dict(ckpt["coarse"])
        fine.load_state_dict(ckpt["fine"])
        opt.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt.get("iter", 0)
        best_psnr = ckpt.get("best_psnr", 0.0)
        print(f"[resume] {args.resume} @ iter {start_iter}")

    logger = TBLogger(os.path.join(args.out, "tb"), enabled=args.tensorboard)
    K = torch.tensor(scene.K, device=device, dtype=torch.float32)
    center = torch.tensor(scene.center, device=device, dtype=torch.float32)
    radius = torch.tensor(scene.radius, device=device, dtype=torch.float32)
    bg = tuple(float(c) for c in scene.bg_color)
    prior = None
    if args.cyl_centre is not None:
        prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                              args.cyl_z[0], args.cyl_z[1])
        print(f"[prior] cylinder centre {prior.cx:.4f},{prior.cy:.4f} r={prior.r:.3f} "
              f"z {prior.z_lo:.2f}..{prior.z_hi:.2f}")
    sky = sky_color if args.sky else None
    if sky is not None:
        print("[sky] textured analytic background enabled")
    near = 1e-3 if scene.near <= 0 else scene.near

    loss_meter, timer = AverageMeter(), time.time()
    metrics = []
    for it in range(start_iter, args.iters):
        frac = it / max(args.iters - 1, 1)
        lr = args.lr * (args.lr_final / args.lr) ** frac
        for g in opt.param_groups:
            g["lr"] = lr

        fi = train_idx[torch.randint(len(train_idx), (1,)).item()]
        c2w = torch.tensor(scene.c2w[fi], device=device, dtype=torch.float32)
        sel = sample_ray_pixels(scene, fi, args.batch, args.fg_ratio, device)
        o, d = ray_batch(scene, c2w, K, sel, device)

        if args.no_clip:
            t0 = torch.full((args.batch,), near, device=device)
            t1 = torch.full((args.batch,), scene.far, device=device)
        else:
            t0, t1 = sphere_clip(o, d, center, radius, near, scene.far)

        if prior is not None:
            t0, t1 = prior.clip(o, d, t0, t1)
        out = render_rays(coarse, o, d, t0, t1, args.n_coarse, args.n_fine,
                          perturb=True, bg=bg, model_fine=fine,
                          mask_fn=None if prior is None else prior.mask_fn,
                          sky=sky)
        gt = torch.tensor(scene.images[fi], device=device,
                          dtype=torch.float32).reshape(-1, 3)[sel] / 255.0

        loss = torch.nn.functional.mse_loss(out["rgb"], gt)
        if fine is not None and args.n_fine > 0:
            loss = loss + torch.nn.functional.mse_loss(out["rgb_coarse"], gt)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        loss_meter.update(loss.item())
        logger.step = it
        if (it + 1) % args.log_every == 0:
            dt = time.time() - timer
            timer = time.time()
            ips = args.log_every / dt
            eta = (args.iters - it - 1) / max(ips, 1e-9) / 60
            print(f"[{it+1:6d}/{args.iters}] loss={loss_meter.avg:.5f} "
                  f"psnr={-10*math.log10(max(loss_meter.avg,1e-12)):.2f} "
                  f"lr={lr:.2e} {ips*args.batch/1e5:.2f}Mray/s eta={eta:.1f}min")
            logger.scalar("train/loss", loss_meter.avg, it)
            loss_meter.reset()

        if args.eval_every > 0 and (it + 1) % args.eval_every == 0:
            p, s, secs = evaluate(coarse, fine, scene, device, args.eval_images,
                                  os.path.join(args.out, "renders"), it + 1,
                                  args.n_coarse, args.n_fine, prior=prior, sky=sky)
            print(f"[eval {it+1}] PSNR={p:.2f} SSIM={s:.4f} ({secs:.1f}s)")
            logger.scalar("test/psnr", p, it)
            logger.scalar("test/ssim", s, it)
            metrics.append(dict(iter=it + 1, psnr=p, ssim=s))
            with open(os.path.join(args.out, "metrics.json"), "w") as fh:
                json.dump(metrics, fh, indent=1)
            best_psnr = max(best_psnr, p)

        if args.save_every > 0 and (it + 1) % args.save_every == 0:
            save_ckpt(os.path.join(args.out, f"ckpt_{it+1:06d}.pt"),
                      coarse=coarse.state_dict(), fine=fine.state_dict(),
                      optimizer=opt.state_dict(), iter=it + 1,
                      best_psnr=best_psnr, args=vars(args))

    save_ckpt(os.path.join(args.out, "ckpt_last.pt"),
              coarse=coarse.state_dict(), fine=fine.state_dict(),
              optimizer=opt.state_dict(), iter=args.iters, best_psnr=best_psnr,
              args=vars(args))
    final_psnr, final_ssim, _ = evaluate(coarse, fine, scene, device,
                                         len(scene.indices("test")),
                                         os.path.join(args.out, "renders"), args.iters,
                                         args.n_coarse, args.n_fine, prior=prior, sky=sky)
    print(f"[final] test PSNR={final_psnr:.2f} SSIM={final_ssim:.4f}")
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics + [dict(iter=args.iters, psnr=final_psnr, ssim=final_ssim,
                                  final=True)], fh, indent=1)
    logger.close()


if __name__ == "__main__":
    main()
