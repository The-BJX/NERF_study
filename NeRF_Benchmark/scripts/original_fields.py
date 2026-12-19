"""Upstream field modules attached to the common fixed-sample renderer."""

import sys
import os
import runpy
import types
from pathlib import Path as P
import torch as t
from torch import nn

sys.path[:0] = [
    "environments/fields",
    "repos/instant-ngp/dependencies/tiny-cuda-nn/bindings/torch",
    "repos/nvdiffrast",
]
dll = os.add_dll_directory(str(P("environments/cuda/Library/bin").resolve()))


# Both upstream repositories use the same top-level package. Retain one
# module tree per implementation so Gin registrations happen only once.
_packages = {}
_active = None


def select_field(kind):
    global _active
    if kind == _active:
        return
    modules = {
        k: v
        for k, v in sys.modules.copy().items()
        if k == "neural_field" or k.startswith("neural_field.")
    }
    _packages[_active] = modules
    for key in modules:
        del sys.modules[key]
    sys.modules.update(_packages.get(kind, {}))
    _active = kind


class Original(nn.Module):
    def __init__(self, a, D):
        super().__init__()
        self.kind = a.method
        if a.method in ("tu", "ru"):
            select_field(a.method)
        self.mid = D.mid
        self.size = (D.hi - D.lo).max()
        self.f = D.K[0, 0]
        if self.kind == "ku":
            sys.path.insert(0, "repos/k-planes")
            from plenoxels.models.kplane_field import KPlaneField

            grid = dict(
                grid_dimensions=2,
                input_coordinate_dim=3,
                output_coordinate_dim=16,
                resolution=[32] * 3,
            )
            self.field = KPlaneField(
                t.stack([D.lo, D.hi]),
                [grid],
                True,
                [1, 2, 4],
                False,
                0,
                None,
                t.exp,
                False,
                None,
                None,
            )
        if self.kind == "tu":
            sys.path.insert(0, "repos/Tri-MipRF")
            from neural_field.field.trimipRF import TriMipRF

            self.field = TriMipRF(6, 256, 16)
        if self.kind == "ru":
            sys.path.insert(0, "repos/Rip-NeRF")
            import gin
            import tri_encoding_cuda

            mod = types.ModuleType("cuda")
            mod._C = tri_encoding_cuda
            sys.modules["neural_field.encoding.rip_encoding_internal.cuda"] = mod
            from neural_field.field.ripnerf import RipNerf

            gin.bind_parameter("RipEncoding.plane_res", 256)
            gin.bind_parameter("RipEncoding.n_levels", 6)
            self.field = RipNerf()
        if self.kind == "nu":
            sys.path.insert(0, "repos/NeuRBF")
            from easydict import EasyDict
            from nerf_tensorf.network import TensorVMSplitRBF

            c = EasyDict(
                runpy.run_path(
                    "repos/NeuRBF/configs/nerf_tensorf/nerf_synthetic_3m.py"
                )["config"]
            )
            c.rbf_config.init_rbf = False
            c.rbf_config.kc_init_config["0"]["type"] = "none"
            c.rbf_config.n_kernel = 24**3
            c.N_voxel_real_final = 128**3
            self.field = TensorVMSplitRBF(
                t.stack([D.lo, D.hi]),
                [128] * 3,
                "cuda",
                args=c,
                gridSize_real=[128] * 3,
                init_data=None,
                density_n_comp=c.n_lamb_sigma,
                appearance_n_comp=c.n_lamb_sh,
                app_dim=None,
                shadingMode=c.shadingMode,
                view_pe=c.view_pe,
                fea_pe=c.fea_pe,
                featureC=c.featureC,
                density_shift=-4,
            )

    def groups(self):
        if self.kind == "nu":
            return self.field.get_optparam_groups(0.02, 0.001)
        g = self.field.grids if self.kind == "ku" else self.field.encoding
        ids = set(map(id, g.parameters()))
        return [
            dict(params=g.parameters(), lr=0.01),
            dict(
                params=[
                    p
                    for p in self.field.parameters()
                    if id(p) not in ids and p.requires_grad
                ],
                lr=0.001,
            ),
        ]

    def forward(self, x, d):
        m = self.field
        u = (x - self.mid) / self.size + 0.5
        if self.kind == "ku":
            out = m(x[:, None], d)
            return out["rgb"][:, 0], out["density"].reshape(-1, 1) / self.size
        if self.kind == "nu":
            q = (u * 2 - 1).clamp(-0.99999, 0.99999)
            den = m.feature2density(m.compute_densityfeature(q)).reshape(-1, 1)
            features = m.compute_appfeature(q, m.compute_rbf(q))
            color, _ = m.renderModule(q, d, features)
            return color, den * 25 / self.size * ((u > 0) & (u < 1)).all(-1, True)
        span = (x - self.origin).norm(dim=-1) / self.f / self.size
        if self.kind == "tu":
            h = m.query_density(u, span.clamp_min(1e-8).log2(), True)
        else:
            axis = d[:, :, None] * d[:, None, :]
            cov = (
                span[:, None, None] ** 2 * (t.eye(3, device=x.device) - axis)
                + axis / 48**2
            ) / 12
            h = m.query_density(u, cov, return_feat=True)
        return m.query_rgb(d, h["feature"])["rgb"], h["density"] / self.size
