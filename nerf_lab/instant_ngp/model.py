"""Instant-NGP style multi-resolution hash grid, implemented in pure PyTorch.

Why re-implement instead of using tiny-cuda-nn?  tiny-cuda-nn has to be compiled
against the exact CUDA/PyTorch pair on the target machine; on a freshly installed
CUDA 13 box that is the single most common source of failed setups.  A pure
PyTorch hash grid is maybe 2-4x slower per step but installs with ``pip install
torch`` and trains this 200-view scene in minutes.

Reference: Muller et al., "Instant Neural Graphics Primitives with a Multiresolution
Hash Encoding", SIGGRAPH 2022.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# large primes, as used by the reference implementation
_PRIMES = (1, 2654435761, 805459861)


class HashGridEncoder(nn.Module):
    """L levels of 3D voxel grids, each stored in a hash table of size 2^k.

    For every level we compute trilinear corner weights the usual way; the 8
    corner indices are hashed into the level's table and the F-dim features are
    gathered and blended.
    """

    def __init__(self, n_levels: int = 16, n_features: int = 2,
                 log2_hash_size: int = 19, base_res: int = 16, max_res: int = 512):
        super().__init__()
        self.n_levels = n_levels
        self.n_features = n_features
        self.log2_hash_size = log2_hash_size

        growth = math.exp(math.log(max_res / base_res) / max(n_levels - 1, 1))
        res = [base_res * growth ** i for i in range(n_levels)]
        # One power-of-two table per level so the hash can use a bitwise AND
        # instead of an integer modulo (modulo is ~20x slower on the GPU).
        self.table_size = 2 ** log2_hash_size
        offsets = [i * self.table_size for i in range(n_levels)]
        self.register_buffer("resolutions", torch.tensor(res, dtype=torch.float32))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))
        self.register_buffer("corner_hash", torch.tensor(
            [bx * _PRIMES[0] + by * _PRIMES[1] + bz * _PRIMES[2]
             for bx in (0, 1) for by in (0, 1) for bz in (0, 1)], dtype=torch.int64))
        # small random init (as in tiny-cuda-nn) breaks the symmetry between
        # table entries, which all-zero init would keep for a while
        acc = n_levels * self.table_size
        self.params = nn.Parameter(
            torch.empty(acc, n_features).uniform_(-1e-4, 1e-4))

    @property
    def out_dim(self) -> int:
        return self.n_levels * self.n_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (P,3) in [0,1] -> (P, L*F) features."""
        P = x.shape[0]
        mask = self.table_size - 1
        corner = self.corner_hash[None, :]
        outs = []
        for l in range(self.n_levels):
            res = self.resolutions[l]
            g = x * res
            i0f = torch.floor(g)
            f = g - i0f
            i0 = i0f.to(torch.int64)

            base = (i0[:, 0] * _PRIMES[0] + i0[:, 1] * _PRIMES[1]
                    + i0[:, 2] * _PRIMES[2])
            h = (base[:, None] + corner) & mask                       # (P,8)
            feats = self.params[h + self.offsets[l]]                   # (P,8,F)

            wx = torch.stack([1.0 - f[:, 0], f[:, 0]], 1)             # (P,2)
            wy = torch.stack([1.0 - f[:, 1], f[:, 1]], 1)
            wz = torch.stack([1.0 - f[:, 2], f[:, 2]], 1)
            w = (wx[:, :, None, None] * wy[:, None, :, None]
                 * wz[:, None, None, :]).reshape(P, 8)
            outs.append((feats * w[..., None]).sum(1))
        return torch.cat(outs, -1)


class SinusoidalDirEncoding(nn.Module):
    def __init__(self, n_freqs: int = 4):
        super().__init__()
        self.register_buffer("bands", 2.0 ** torch.arange(n_freqs, dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        return 3 + 6 * len(self.bands)

    def forward(self, d):
        out = [d]
        for b in self.bands:
            out.append(torch.sin(d * b * math.pi))
            out.append(torch.cos(d * b * math.pi))
        return torch.cat(out, -1)


class NGPModel(nn.Module):
    """Hash grid -> tiny MLP. Density is predicted from the feature path only."""

    def __init__(self, bbox_min, bbox_max, n_levels: int = 16, n_features: int = 2,
                 log2_hash_size: int = 19, base_res: int = 16, max_res: int = 512,
                 hidden: int = 64, n_hidden: int = 2, dir_freqs: int = 4):
        super().__init__()
        bbox_min = torch.as_tensor(bbox_min, dtype=torch.float32)
        bbox_max = torch.as_tensor(bbox_max, dtype=torch.float32)
        size = (bbox_max - bbox_min).max().clamp_min(1e-6)      # cube, keep aspect
        center = 0.5 * (bbox_min + bbox_max)
        lo = center - 0.5 * size
        self.register_buffer("norm_offset", lo)
        self.register_buffer("norm_scale", 1.0 / size)

        self.encoder = HashGridEncoder(n_levels, n_features, log2_hash_size,
                                       base_res, max_res)
        self.dir_enc = SinusoidalDirEncoding(dir_freqs)

        in_dim = self.encoder.out_dim + self.dir_enc.out_dim
        self.lin0 = nn.Linear(in_dim, hidden)
        self.hidden = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_hidden)])
        self.head_density = nn.Linear(hidden, 1)
        self.head_color = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head_density.weight)
        nn.init.constant_(self.head_density.bias, -8.0)
        nn.init.zeros_(self.head_color.bias)
        self.hidden_dim = hidden

    def features(self, xyz: torch.Tensor) -> torch.Tensor:
        x = (xyz - self.norm_offset) * self.norm_scale
        return self.encoder(x)

    def forward(self, xyz: torch.Tensor, view_dir: torch.Tensor):
        feat = self.features(xyz)
        d = self.dir_enc(view_dir)
        h = F.relu(self.lin0(torch.cat([feat, d], -1)))
        for layer in self.hidden:
            h = F.relu(layer(h))
        sigma = F.softplus(self.head_density(h))
        rgb = torch.sigmoid(self.head_color(h))
        return rgb, sigma

    def grid_parameters(self):
        return [self.encoder.params]

    def net_parameters(self):
        return [p for n, p in self.named_parameters() if not n.endswith("encoder.params")]
