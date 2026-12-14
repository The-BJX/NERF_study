"""Train the Instant-NGP style hash-grid NeRF (pure PyTorch).

    python -m instant_ngp.train --data data/sword --out runs/instant_ngp

Speed comes from three things, all of which are implemented here:
  * a multi-resolution hash grid instead of positional encoding (features are
    looked up, not synthesised by the MLP);
  * a tiny MLP (64 wide, 2 hidden layers) instead of 8x256;
  * rays clipped to the scene bounding sphere + a coarse-to-fine sample split,
    so most samples actually hit the object.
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
from instant_ngp.model import NGPModel


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="data/sword")
    p.add_argument("--out", default="runs/instant_ngp")
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--iters", type=int, default=25000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--n-coarse", type=int, default=48)
    p.add_argument("--n-importance", type=int, default=48)
    p.add_argument("--levels", type=int, default=16)
    p.add_argument("--features", type=int, default=2)
    p.add_argument("--log2-hash", type=int, default=19)
    p.add_argument("--base-res", type=int, default=16)
    p.add_argument("--max-res", type=int, default=512)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--n-hidden", type=int, default=2)
    p.add_argument("--grid-lr", type=float, default=1e-2)
    p.add_argument("--net-lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=0.1,
                   help="final lr as a fraction of the initial lr")
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-images", type=int, default=6)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--lambda-alpha", type=float, default=0.0,
                   help="weight of the background opacity loss (uses the masks): penalises acc on background rays")
    p.add_argument("--sky", action="store_true",
                   help="composite/train against the analytic textured sky (kills floaters)")
    p.add_argument("--cyl-centre", type=float, nargs=2, default=None,
                   help="x,y of the turntable axis in world coords (enables the cylinder prior)")
    p.add_argument("--cyl-radius", type=float, default=0.075)
    p.add_argument("--cyl-z", type=float, nargs=2, default=[-0.20, 0.02])
    p.add_argument("--fg-ratio", type=float, default=0.0,
                   help="fraction of rays drawn from the object mask (0 = uniform). "
                        "NeRF needs ~0.5 here to avoid collapsing to the empty "
                        "scene; the hash grid does not - measured 32.4 dB with 0.0 "
                        "vs 30.2 dB with 0.5 on this dataset, because its density "
                        "activation (softplus) needs background rays to stay low.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.iters, args.downscale, args.batch = 300, 8, 512
        args.eval_every, args.save_every, args.log_every = 150, 150, 50
        args.n_coarse, args.n_importance = 32, 32
        args.levels, args.max_res = 8, 128

    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scene = load_scene(args.data, downscale=args.downscale)
    train_idx = scene.indices("train")
    print(f"[data] {scene.name}: {len(train_idx)} train / "
          f"{len(scene.indices('test'))} test views, {scene.width}x{scene.height}, "
          f"device={device}")

    model = NGPModel(scene.bounds_min, scene.bounds_max, n_levels=args.levels,
                     n_features=args.features, log2_hash_size=args.log2_hash,
                     base_res=args.base_res, max_res=args.max_res,
                     hidden=args.hidden, n_hidden=args.n_hidden).to(device)
    opt = torch.optim.Adam(
        [{"params": model.grid_parameters(), "lr": args.grid_lr},
         {"params": model.net_parameters(), "lr": args.net_lr}],
        betas=(0.9, 0.99), eps=1e-15)
    n_grid = sum(p.numel() for p in model.grid_parameters())
    n_net = sum(p.numel() for p in model.net_parameters())
    print(f"[model] hash table {n_grid/1e6:.2f}M floats, MLP {n_net/1e3:.1f}k params, "
          f"levels={args.levels} max_res={args.max_res}")

    start_iter, best_psnr = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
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

    loss_meter, ray_meter, timer = AverageMeter(), AverageMeter(), time.time()
    metrics = []
    for it in range(start_iter, args.iters):
        frac = it / max(args.iters - 1, 1)
        scale = args.lr_final ** frac
        for g, base in zip(opt.param_groups, (args.grid_lr, args.net_lr)):
            g["lr"] = base * scale

        fi = train_idx[torch.randint(len(train_idx), (1,)).item()]
        c2w = torch.tensor(scene.c2w[fi], device=device, dtype=torch.float32)
        sel = sample_ray_pixels(scene, fi, args.batch, args.fg_ratio, device)
        o, d = rays_for_frame(c2w, K, scene.height, scene.width)
        o, d = o.reshape(-1, 3)[sel], d.reshape(-1, 3)[sel]
        t0, t1 = sphere_clip(o, d, center, radius, near, scene.far)
        if prior is not None:
            t0, t1 = prior.clip(o, d, t0, t1)

        out = render_rays(model, o, d, t0, t1, args.n_coarse, args.n_importance,
                          perturb=True, bg=bg, model_fine=model,
                          mask_fn=None if prior is None else prior.mask_fn,
                          sky=sky)
        gt = torch.tensor(scene.images[fi], device=device,
                          dtype=torch.float32).reshape(-1, 3)[sel] / 255.0
        loss = torch.nn.functional.mse_loss(out["rgb"], gt)
        if args.lambda_alpha > 0.0:
            # supervise transparency where the mask says background: the sky
            # prior only constrains the ray's total opacity, this says *which*
            # rays must be transparent, which is what kills the rim of density
            # along the cylinder wall.
            m = torch.as_tensor(scene.masks[fi], device=device,
                                dtype=torch.float32).reshape(-1)[sel]
            bg_w = (1.0 - m).unsqueeze(-1)
            loss_alpha = (out["acc"] * bg_w).sum() / bg_w.sum().clamp_min(1.0)
            loss = loss + args.lambda_alpha * loss_alpha

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        loss_meter.update(loss.item())
        ray_meter.update(args.batch)
        logger.step = it
        if (it + 1) % args.log_every == 0:
            dt = time.time() - timer
            timer = time.time()
            ips = args.log_every / dt
            print(f"[{it+1:6d}/{args.iters}] loss={loss_meter.avg:.5f} "
                  f"psnr={-10*math.log10(max(loss_meter.avg,1e-12)):.2f} "
                  f"lr={scale:.2f}x {ips:.1f} it/s "
                  f"eta={(args.iters-it-1)/max(ips,1e-9)/60:.1f}min")
            logger.scalar("train/loss", loss_meter.avg, it)
            loss_meter.reset()

        if args.eval_every > 0 and (it + 1) % args.eval_every == 0:
            p, s, secs = evaluate(model, model, scene, device, args.eval_images,
                                  os.path.join(args.out, "renders"), it + 1,
                                  args.n_coarse, args.n_importance, prior=prior, sky=sky)
            print(f"[eval {it+1}] PSNR={p:.2f} SSIM={s:.4f} ({secs:.1f}s)")
            logger.scalar("test/psnr", p, it)
            logger.scalar("test/ssim", s, it)
            metrics.append(dict(iter=it + 1, psnr=p, ssim=s))
            with open(os.path.join(args.out, "metrics.json"), "w") as fh:
                json.dump(metrics, fh, indent=1)
            best_psnr = max(best_psnr, p)

        if args.save_every > 0 and (it + 1) % args.save_every == 0:
            save_ckpt(os.path.join(args.out, f"ckpt_{it+1:06d}.pt"),
                      model=model.state_dict(), optimizer=opt.state_dict(),
                      iter=it + 1, best_psnr=best_psnr, args=vars(args))

    save_ckpt(os.path.join(args.out, "ckpt_last.pt"), model=model.state_dict(),
              optimizer=opt.state_dict(), iter=args.iters, best_psnr=best_psnr,
              args=vars(args))
    p, s, _ = evaluate(model, model, scene, device, len(scene.indices("test")),
                       os.path.join(args.out, "renders"), args.iters,
                       args.n_coarse, args.n_importance, prior=prior, sky=sky)
    print(f"[final] test PSNR={p:.2f} SSIM={s:.4f}")
    metrics.append(dict(iter=args.iters, psnr=p, ssim=s, final=True))
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    logger.close()


if __name__ == "__main__":
    main()
