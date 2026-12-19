"""Explicitly modified static field pilots. See docs/methods.md."""

import torch as t
from torch import nn
from torch.nn import functional as F


class Planes(nn.Module):
    def __init__(self, mode, D):
        super().__init__()
        self.mode = mode
        self.mid = D.mid
        self.size = (D.hi - D.lo).max()
        self.f = D.K[0, 0]
        self.res = 128
        self.grids = nn.ParameterList()
        if mode == "kp":
            for r in [32, 64, 128]:
                self.grids.append(nn.Parameter(t.empty(3, 12, r, r).uniform_(0.1, 0.5)))
            dim = 36
        elif mode == "rbf":
            self.grids.append(nn.Parameter(t.randn(3, 16, 128, 128) * 0.1))
            self.grids.append(nn.Parameter(t.randn(3, 16, 128, 1) * 0.1))
            self.grids.append(nn.Parameter(t.randn(24**3, 16) * 1e-4))
            self.grids.append(nn.Parameter(t.zeros(24**3, 3)))
            self.grids.append(nn.Parameter(t.zeros(24**3, 3)))
            self.register_buffer("corners", t.cartesian_prod(*[t.arange(2)] * 3))
            dim = 64
        else:
            n = 4 if mode == "rip" else 3
            self.grids.append(
                nn.Parameter(t.empty(n, 12, 128, 128).uniform_(-0.01, 0.01))
            )
            dim = 12 * n
            if mode == "rip":
                v = F.normalize(
                    t.tensor([[1.0, 1, 1], [1.0, 1, -1], [1.0, -1, 1], [1.0, -1, -1]])
                )
                u = F.normalize(t.linalg.cross(v, t.tensor([[0.0, 0, 1.0]])))
                self.register_buffer("basis", t.stack([u, t.linalg.cross(v, u)], 1))
        self.decoder = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 17)),
                nn.Sequential(nn.Linear(16 + 15, 64), nn.ReLU(), nn.Linear(64, 3)),
            ]
        )

    def forward(self, x, d):
        u = (x - self.mid) * 2 / self.size
        uv = t.stack([u[:, [1, 2]], u[:, [0, 2]], u[:, [0, 1]]])

        def sample(g, q=uv):
            return F.grid_sample(
                g, q[:, None], align_corners=self.mode == "kp", padding_mode="border"
            )[:, :, 0].permute(2, 0, 1)

        if self.mode == "kp":
            h = t.cat([sample(g).prod(1) for g in self.grids], -1)
        elif self.mode == "rbf":
            q = u.T.unsqueeze(-1)
            vm = sample(self.grids[0]) * sample(self.grids[1], t.cat([q * 0, q], -1))
            xyz = ((u + 1) * 11.5).clamp(0, 22.999)
            near = xyz.long()[:, None] + self.corners
            delta = xyz[:, None] - near
            ix = near[..., 0] * 576 + near[..., 1] * 24 + near[..., 2]
            r = (
                (
                    (delta - 0.5 * self.grids[3][ix].tanh())
                    * self.grids[4][ix].clamp(-3, 3).exp()
                )
                .square()
                .sum(-1)
            )
            local = (self.grids[2][ix] / (1 + r[..., None])).sum(1)
            h = t.cat([vm.flatten(1), local], -1)
        else:
            span = (x - self.origin).norm(dim=-1) * self.res / (self.f * self.size)
            base = self.grids[0]
            if self.mode == "tri":
                level = span.clamp_min(1).log2().clamp_max(3)
                h = 0
                for i in range(4):
                    if i:
                        base = F.avg_pool2d(base, 2)
                    h = (
                        h
                        + sample(base).flatten(1)
                        * (1 - (level - i).abs()).relu()[:, None]
                    )
            else:
                proj = t.einsum("pck,nk->pnc", self.basis, u)
                # Project covariance of a transverse pixel footprint and finite ray interval.
                dot = t.einsum("pck,nk->npc", self.basis, d).square().clamp(0, 1)
                lod = (
                    (
                        (1 - dot) * span[:, None, None].square()
                        + dot * (self.res / 48) ** 2
                    )
                    .clamp_min(1)
                    .log2()
                    .mul(0.5)
                    .clamp_max(2)
                )
                h = 0
                for i in range(3):
                    for j in range(3):
                        g = F.avg_pool2d(base, (2**j, 2**i)) if i + j else base
                        w = (1 - (lod[..., 0] - i).abs()).relu() * (
                            1 - (lod[..., 1] - j).abs()
                        ).relu()
                        h = h + sample(g, proj) * w[..., None]
                h = h.flatten(1)
        out = self.decoder[0](h)
        sigma = (
            out[:, :1].clamp(-12, 9).exp()
            / self.size
            * (u.abs().amax(-1, keepdim=True) <= 1)
        )
        view = t.cat([d, d.sin(), d.cos(), (d * 4).sin(), (d * 4).cos()], -1)
        return self.decoder[1](t.cat([out[:, 1:], view], -1)).sigmoid(), sigma
