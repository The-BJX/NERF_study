"""Re-evaluate a checkpoint (same pipeline as training, optional cylinder prior).

Used when the evaluation path in a finished run did not match training (e.g. the
cylinder prior was applied in training but not in eval, which spread the fixed
sample budget over the whole bounding sphere and reported a bogus score).

    python -m scripts.reeval --ckpt runs/ngp_p3_cyl/ckpt_last.pt --data data/real_pos3 \
        --impl ngp --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.20 0.02
"""
from __future__ import annotations

import argparse
import os

import torch

from common.data import load_scene
from common.eval_utils import evaluate
from common.prior import CylinderPrior
from scripts.render_orbit import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="ngp", choices=["nerf", "ngp"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--n-images", type=int, default=0, help="0 = all test views")
    ap.add_argument("--n-coarse", type=int, default=0, help="0 = trainer defaults")
    ap.add_argument("--n-importance", type=int, default=0)
    ap.add_argument("--cyl-centre", type=float, nargs=2, default=None)
    ap.add_argument("--cyl-radius", type=float, default=0.075)
    ap.add_argument("--cyl-z", type=float, nargs=2, default=[-0.20, 0.02])
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    scene = load_scene(args.data)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, extra = build_model(args.impl, ckpt, scene, device)
    a = ckpt["args"]
    n_coarse = args.n_coarse or a.get("n_coarse", 64)
    n_imp = args.n_importance or a.get("n_importance", a.get("n_fine", 0))
    prior = None
    if args.cyl_centre is not None:
        prior = CylinderPrior(tuple(args.cyl_centre), args.cyl_radius,
                              args.cyl_z[0], args.cyl_z[1])
        print(f"[reeval] prior r={prior.r} z {prior.z_lo}..{prior.z_hi}")
    n_images = args.n_images or (10 ** 6)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "reeval")
    p, s, secs = evaluate(model, extra, scene, device, n_images, out, 999999,
                          n_coarse, n_imp, split=args.split, prior=prior)
    print(f"[reeval] {args.split}: PSNR={p:.2f} SSIM={s:.4f} ({secs:.1f}s)")


if __name__ == "__main__":
    main()
