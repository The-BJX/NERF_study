"""Detached, training-only evidence. All world lengths use the target bounds."""
import torch as t
import torch.nn.functional as F


def lattice(D, n):
    u = t.linspace(0, 1, n, device=D.lo.device)
    z, y, x = t.meshgrid(u, u, u, indexing="ij")
    return D.lo + t.stack([x, y, z], -1).reshape(-1, 3)*(D.hi-D.lo)


def lookup(D, volume, x):
    coords = 2*(x-D.lo)/(D.hi-D.lo)-1
    return F.grid_sample(volume, coords.reshape(1, 1, 1, -1, 3),
                         align_corners=True).reshape(x.shape[:-1])


class Evidence:
    def __init__(self, D, args):
        self.D, self.a = D, args
        self.ell = 2*D.rad/128
        self.grid = None
        self.ids = D.ids["train"]
        self.cameras = D.C[self.ids]
        # Foreground dilation protects boundaries against mask and calibration errors.
        masks = t.stack([D.image(i, "train")[1].reshape(D.h, D.w) for i in self.ids])
        self.masks = F.max_pool2d(masks[:, None], 3, 1, 1)[:, 0]

    @t.no_grad()
    def refresh(self, model, ema=True):
        n = self.a.grid
        s = t.cat([model.sigma(x).flatten() for x in lattice(self.D, n).split(8192)])
        s = s.view(1, 1, n, n, n)
        self.grid = .8*self.grid + .2*s if ema and self.grid is not None else s

    @t.no_grad()
    def weights(self, x, sigma, visibility=True):
        D = self.D
        count = x.new_zeros(len(x))
        empty, best = count.clone(), count.clone()
        steps = self.a.march
        u = (t.arange(steps, device=x.device)+.5)/steps
        for start in range(0, len(self.ids), 8):
            C = self.cameras[start:start+8]
            o = C[:, None, :3, 3]
            diff = x[None]-o
            uv = diff @ C[:, :3, :3] @ D.K.T
            i, j = (uv[..., :2]/uv[..., 2:].clamp_min(1e-7)).floor().long().unbind(-1)
            ok = (uv[..., 2]>0)&(i>=0)&(i<D.w)&(j>=0)&(j<D.h)
            mask = self.masks[start:start+8]
            val = mask[t.arange(len(C), device=x.device)[:, None],
                       j.clamp(0, D.h-1), i.clamp(0, D.w-1)]
            count += ok.sum(0)
            empty += (ok & (val < .05)).sum(0)
            if not visibility:
                continue
            # Midpoint quadrature from ray-box entry to just before x.
            dist = diff.norm(dim=-1).clamp_min(1e-8)
            d = diff/dist[..., None]
            inv = t.where(d.abs()<1e-8, t.full_like(d, 1e-8), d).reciprocal()
            entry = t.minimum((D.lo-o)*inv, (D.hi-o)*inv).amax(-1).clamp_min(0)
            length = (dist-self.ell-entry).clamp_min(0)
            pts = o[:, :, None, :] + d[:, :, None, :]*(entry[..., None]+length[..., None]*u)[..., None]
            depth = lookup(D, self.grid, pts).mean(-1)*length
            best = t.maximum(best, ((-depth).exp()*ok).amax(0))
        free = (1-(-empty/3).exp())*(1-(-8*(empty/count.clamp_min(1)-.1).relu()).exp())
        known = (count>0).float()
        hidden = known*(1-best).square()
        contribution = best*(-t.expm1(-sigma.detach().flatten()*self.ell))
        unused = known*(-contribution/.01).exp()
        return free, hidden, unused

    def penalty(self, model, method, k, teacher=None):
        a, D = self.a, self.D
        gen = t.Generator(device=D.lo.device).manual_seed(a.seed*1000000+k)
        x = D.lo + t.rand((a.points, 3), generator=gen, device=D.lo.device)*(D.hi-D.lo)
        s = model.sigma(x).flatten()
        tau = s*self.ell
        if method == "S1":
            return a.sparse*tau.mean()
        if method == "S2":
            return a.sparse*tau.log1p().mean()
        need = method != "S5" or teacher is not None
        if need and (self.grid is None or k % a.refresh == 0):
            self.refresh(model)
        free, hidden, unused = self.weights(x, s, need)
        if method in ("S3", "S4"):
            weight = hidden if method == "S3" else unused
            return a.sparse*(weight*tau.log1p()).mean()
        loss = a.free*(free*tau).mean() if method != "prior" else tau.new_zeros(())
        unknown = (1-free)*hidden
        if method == "S6":
            loss = loss + a.sparse*(unknown*tau.log1p()).mean()
        if teacher is not None:
            with t.no_grad():
                # Frozen shared prior conditioned on current detached shape code.
                if model.latent:
                    teacher.shape.copy_(model.shape)
                ref = teacher.sigma(x, prior_only=True).flatten()*self.ell
            loss = loss + a.prior*(unknown*(tau.log1p()-ref.log1p()).square()).mean()
        return loss

    @t.no_grad()
    def make_filter(self, model):
        if self.a.filter != "free":
            self.refresh(model, ema=False)
        factors = []
        for x in lattice(self.D, self.a.grid).split(512):
            f, h, _ = self.weights(x, model.sigma(x), self.a.filter != "free")
            factors.append((-self.a.eta*(f if self.a.filter == "free" else h)).exp())
        volume = t.cat(factors).view(1, 1, *([self.a.grid]*3))
        def apply(x):
            inside = ((x>=self.D.lo)&(x<=self.D.hi)).all(-1)
            return t.where(inside, lookup(self.D, volume, x), 1.)
        return apply
