"""H1-compatible field and normalized transferable fields."""
import math
import torch as t
from torch import nn
from torch.nn import functional as F
from run import Field, NGPModel, render_rays


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, m))


class Radiance(nn.Module):
    def __init__(self, data, kind):
        super().__init__()
        self.kind = kind
        self.net = NGPModel(data.lo, data.hi, n_levels=8, log2_hash_size=16, max_res=256)
        self.register_buffer("axis", t.tensor([1., -1., -1.] if data.real else [1., 1., 1.]))
        self.local = kind in ("P4", "P5", "P6", "P7", "P8")
        self.latent = self.local and kind != "P4"
        if self.local:
            # Fourier features of canonical coordinates, optionally shape-conditioned.
            self.prior = mlp(27 + (16 if self.latent else 0), 16)
        if self.latent:
            self.shape = nn.Parameter(t.zeros(16))
            self.texture = nn.Parameter(t.zeros(16))
            self.tint = nn.Linear(16, 16, bias=False)
        if kind == "P5":
            self.net.encoder.requires_grad_(False)

    def fast(self, name):
        return name in ("shape", "texture", "net.encoder.params")

    def features(self, x, prior_only=False):
        if self.kind == "P0":
            return self.net.features(x)
        u = ((x - self.net.norm_offset) * self.net.norm_scale - .5) * self.axis
        if not self.local:
            return self.net.encoder(u + .5)
        pieces = [u]
        for f in (1, 2, 4, 8):
            a = math.pi * f * u
            pieces.extend([a.sin(), a.cos()])
        if self.latent:
            pieces.append(self.shape.expand(len(x), -1))
        h = self.prior(t.cat(pieces, -1))
        if self.kind != "P5" and not prior_only:
            h = h + self.net.encoder(u + .5)
        return h

    def hidden(self, h, direction):
        n = self.net
        h = F.relu(n.lin0(t.cat((h, n.dir_enc(direction)), -1)))
        for layer in n.hidden:
            h = F.relu(layer(h))
        return h

    def sigma(self, x, h=None, prior_only=False):
        if h is None:
            h = self.features(x, prior_only)
        fixed = x.new_tensor([1., 0., 0.]).expand_as(x)
        s = F.softplus(self.net.head_density(self.hidden(h, fixed)))
        # Transfer in optical thickness per normalized cube, never copy source bounds.
        return s if self.kind == "P0" else s * self.net.norm_scale

    def forward(self, x, d):
        h = self.features(x)
        s = self.sigma(x, h)
        if self.latent:
            h = h + self.tint(self.texture)
        rgb = self.net.head_color(self.hidden(h, d if self.kind == "P0" else d*self.axis))
        return rgb.sigmoid(), s


class Scene(Field):
    def __init__(self, args, data, kind):
        self.a, self.D = args, data
        self.model = Radiance(data, kind).cuda()
        self.offset = 0.
        self.filter = None

    def call(self, o, d, n, f, fit, bg=(1., 1., 1.)):
        def field(x, v):
            if fit and self.offset:
                a = (t.atan2(v[:, 2], v[:, :2].norm(dim=-1)) + self.offset).clamp(
                    -math.pi / 2, math.pi / 2)
                az = t.atan2(v[:, 1], v[:, 0])
                v = t.stack((az.cos()*a.cos(), az.sin()*a.cos(), a.sin()), -1)
            c, s = self.model(x, v)
            if self.filter is not None:
                if fit:
                    raise ValueError("S7 is inference only")
                s = s * self.filter(x)[:, None]
            return c, s
        return render_rays(field, o, d, n, f, 32, 16, fit, bg=bg)
