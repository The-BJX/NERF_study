"""Graphdeco model and CUDA renderer with split-safe adapter."""

import sys
import argparse
import background
import elevation_loss
import math
import torch as t
from types import SimpleNamespace as NS
from pathlib import Path

root = Path("repos/gaussian-splatting")
sys.path[:0] = [
    str(root),
    str(root / "submodules/simple-knn"),
    str(root / "submodules/diff-gaussian-rasterization"),
]
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import getProjectionMatrix
from utils.loss_utils import ssim
from arguments import OptimizationParams


class Graph:
    def __init__(self, a, D):
        self.D = D
        self.a = a
        self.s = 10 if D.real else 1
        D.log_frames("init", D.ids["train"])
        self.extent = (
            float((D.C[D.ids["train"], :3, 3] - D.mid).norm(dim=1).max()) * self.s * 1.1
        )
        self.fx, self.fy = (
            2 * math.atan(D.w / (2 * float(D.K[0, 0]))),
            2 * math.atan(D.h / (2 * float(D.K[1, 1]))),
        )
        proj = getProjectionMatrix(0.01, 100, self.fx, self.fy)
        proj[0, 2] = 2 * float(D.K[0, 2]) / D.w - 1
        proj[1, 2] = 2 * float(D.K[1, 2]) / D.h - 1
        self.proj = proj.T.cuda()
        self.bg = t.ones(3, device="cuda")
        self.pipe = NS(
            debug=False,
            antialiasing=False,
            convert_SHs_python=False,
            compute_cov3D_python=False,
        )
        self.o = OptimizationParams(argparse.ArgumentParser())
        self.o.position_lr_max_steps = a.steps
        self.g = GaussianModel(3)
        pts = (D.lo + t.rand(15000, 3, device="cuda") * (D.hi - D.lo)) * self.s
        self.g.create_from_pcd(
            NS(points=pts.cpu().numpy(), colors=t.rand_like(pts).cpu().numpy()),
            [NS(image_name=str(i)) for i in D.ids["train"]],
            self.extent,
        )
        self.g.training_setup(self.o)

    def camera(self, C):
        C = C.clone()
        C[:3, 3] *= self.s
        R = C[:3, :3]
        v = t.eye(4, device="cuda")
        v[:3, :3] = R.T
        v[:3, 3] = -R.T @ C[:3, 3]
        return NS(
            image_height=self.D.h,
            image_width=self.D.w,
            FoVx=self.fx,
            FoVy=self.fy,
            world_view_transform=v.T,
            full_proj_transform=v.T @ self.proj,
            camera_center=C[:3, 3],
        )

    def params(self):
        return [x["params"][0] for x in self.g.optimizer.param_groups]

    def state(self):
        s = self.g.capture()
        return s[:7], s[7:]

    def restore(self, s):
        self.g.restore(
            tuple(x.cuda() if t.is_tensor(x) else x for x in s[0] + s[1]), self.o
        )

    def train(self, i, k):
        g = self.g
        g.update_learning_rate(k)
        if k % 1000 == 0:
            g.oneupSHdegree()
        ref, mask = self.D.image(i, "train")
        bg = self.bg
        if getattr(self.a, "random_bg", False):
            bg = ref.new_tensor(background.color(self.a.seed, k))
            ref = background.compose(ref, mask, bg)
        y = render(self.camera(self.D.C[i]), g, self.pipe, bg)
        ref = ref.permute(2, 0, 1)
        residual = (y["render"] - ref).abs()
        if hasattr(self.a, "row_bias"):
            rows = t.arange(self.D.h, device=ref.device)
            weights = elevation_loss.training_weights(self.a, rows, self.D.h)
            residual = residual * weights[None, :, None]
        loss = 0.8 * residual.mean() + 0.2 * (
            1 - ssim(y["render"], ref)
        )
        loss.backward()
        with t.no_grad():
            if k < min(15000, self.a.steps * 0.8):
                vis = y["visibility_filter"]
                r = y["radii"]
                g.max_radii2D[vis] = t.maximum(g.max_radii2D[vis], r[vis])
                g.add_densification_stats(y["viewspace_points"], vis)
                if k > 500 and k % 100 == 0 and len(r) < 100000:
                    g.densify_and_prune(
                        0.0002, 0.005, self.extent, 20 if k > 3000 else None, r
                    )
                if k % 3000 == 0 or k == 500:
                    g.reset_opacity()
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)
        return loss.detach()

    def render(self, C):
        cam = self.camera(C)
        y = render(cam, self.g, self.pipe, self.bg)
        o = render(
            cam,
            self.g,
            self.pipe,
            self.bg * 0,
            override_color=t.ones_like(self.g.get_xyz),
        )["render"][0]
        z = o / y["depth"][0].clamp_min(1e-7) / self.s
        return y["render"].permute(1, 2, 0), o, z
