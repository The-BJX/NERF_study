"""Vanilla NeRF network: positional encoding + 8x256 MLP (Mildenhall et al. 2020).

Faithful to the paper's architecture; the integrator lives in ``common.volume``
so that this file only contains the scene representation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, in_dim: int, n_freqs: int, include_input: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.n_freqs = n_freqs
        self.include_input = include_input
        self.register_buffer("freq_bands", 2.0 ** torch.arange(n_freqs, dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        d = 2 * self.in_dim * self.n_freqs
        return d + (self.in_dim if self.include_input else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = [x] if self.include_input else []
        for f in self.freq_bands:
            out.append(torch.sin(x * f * math.pi))
            out.append(torch.cos(x * f * math.pi))
        return torch.cat(out, -1)


class NeRFMLP(nn.Module):
    """8x256 MLP, skip connection at layer 5, view-dependent colour head."""

    def __init__(self, pos_enc: PositionalEncoding, dir_enc: PositionalEncoding,
                 hidden: int = 256, n_layers: int = 8, skip: int = 4,
                 feature_dim: int = 256):
        super().__init__()
        self.pos_enc = pos_enc
        self.dir_enc = dir_enc
        self.skip = skip
        in_dim = pos_enc.out_dim
        dims = []
        for i in range(n_layers):
            if i == 0:
                dims.append(in_dim)
            elif i == skip + 1:
                dims.append(hidden + in_dim)      # after the skip concatenation
            else:
                dims.append(hidden)
        self.layers = nn.ModuleList([nn.Linear(dims[i], hidden) for i in range(n_layers)])
        self.feature = nn.Linear(hidden, feature_dim)
        self.sigma = nn.Linear(hidden, 1)
        nn.init.zeros_(self.sigma.weight)
        nn.init.constant_(self.sigma.bias, -2.0)   # softplus(-2) = 0.13, gentle start
        self.color = nn.Sequential(
            nn.Linear(feature_dim + dir_enc.out_dim, 128), nn.ReLU(True),
            nn.Linear(128, 3))

    def forward(self, xyz: torch.Tensor, view_dir: torch.Tensor):
        pe = self.pos_enc(xyz)
        h = pe
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i == self.skip:
                h = torch.cat([h, pe], -1)
            h = F.relu(h)
        # softplus, not relu: with relu a uniformly negative pre-activation at
        # init gives sigma == 0 for every sample, which makes the rendered image
        # independent of the network (gradient exactly zero) - the run then sits
        # at "empty scene" MSE forever.  softplus keeps a small positive density
        # and a live gradient.
        sigma = F.softplus(self.sigma(h))
        feat = self.feature(h)
        d = self.dir_enc(view_dir)
        rgb = torch.sigmoid(self.color(torch.cat([feat, d], -1)))
        return rgb, sigma


def build_nerf_pair(pos_freqs: int = 10, dir_freqs: int = 4, hidden: int = 256,
                    n_layers: int = 8, skip: int = 4):
    """Coarse and fine networks: same architecture, separate weights (as in the paper)."""
    pos = PositionalEncoding(3, pos_freqs)
    dir_ = PositionalEncoding(3, dir_freqs)
    return (NeRFMLP(pos, dir_, hidden, n_layers, skip),
            NeRFMLP(pos, dir_, hidden, n_layers, skip))
