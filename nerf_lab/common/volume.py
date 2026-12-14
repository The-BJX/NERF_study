"""Generic volume rendering used by both NeRF variants.

A "model" is any callable ``model(xyz (N,3), view_dir (N,3)) -> (rgb (N,3) in
[0,1], sigma (N,))``.  Keeping the renderer generic means the vanilla NeRF and
Instant-NGP share exactly the same integrator, so their differences come from
the scene representation only - which is the point of a baseline comparison.
"""

from __future__ import annotations

import torch


def sample_stratified(t0: torch.Tensor, t1: torch.Tensor, n: int, perturb: bool):
    r = t1 - t0
    u = torch.linspace(0.0, 1.0, n + 1, device=t0.device, dtype=t0.dtype)[None]
    u = u.expand(len(t0), n + 1)
    if perturb:
        mids = 0.5 * (u[..., 1:] + u[..., :-1])
        upper = torch.cat([mids, u[..., -1:]], -1)
        lower = torch.cat([u[..., :1], mids], -1)
        u = lower + (upper - lower) * torch.rand_like(u)
    return t0[:, None] + r[:, None] * u


def sample_pdf(bins, weights, n: int, det: bool = False):
    weights = weights + 1e-5
    pdf = weights / weights.sum(-1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    if bins.shape[-1] < cdf.shape[-1]:           # pad so idx can hit the last edge
        bins = torch.cat([bins, bins[..., -1:]], -1)

    if det:
        u = torch.linspace(0.0, 1.0, n, device=bins.device, dtype=bins.dtype)
        u = u[None].expand(len(bins), n)
    else:
        u = torch.rand(len(bins), n, device=bins.device, dtype=bins.dtype)

    idx = torch.searchsorted(cdf, u.contiguous(), right=True)
    below = torch.clamp(idx - 1, min=0)
    above = torch.clamp(idx, max=cdf.shape[-1] - 1)
    denom = cdf.gather(-1, above) - cdf.gather(-1, below)
    t = (u - cdf.gather(-1, below)) / torch.clamp(denom, min=1e-8)
    return bins.gather(-1, below) + t * (bins.gather(-1, above) - bins.gather(-1, below))


def integrate(model, rays_o, rays_d, t, bg, last_dist: float = 1e10, mask_fn=None,
              sky=None):
    """Composite samples along rays. t: (R, S) sorted sample distances."""
    n_rays, n_samples = t.shape
    d = rays_d[:, None, :].expand(-1, n_samples, -1)
    pts = rays_o[:, None, :] + d * t[..., None]
    view = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    flat = pts.reshape(-1, 3)
    rgb, sigma = model(flat, view.reshape(-1, 3))
    rgb = rgb.reshape(n_rays, n_samples, 3)
    sigma = sigma.reshape(n_rays, n_samples)
    if mask_fn is not None:
        # hard geometric prior: sigma * indicator, gradient is simply zero
        # outside (sparse gradients, not broken ones)
        sigma = sigma * mask_fn(flat).reshape(n_rays, n_samples)

    dists = torch.cat([t[:, 1:] - t[:, :-1],
                       torch.full_like(t[:, :1], last_dist)], -1)
    alpha = 1.0 - torch.exp(-sigma * dists)
    trans = torch.cumprod(
        torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], -1), -1)[:, :-1]
    weights = alpha * trans

    if sky is not None:
        # textured sky: the background colour depends on the ray direction, so a
        # ray that hits any density can no longer reproduce it -> floaters are
        # directly penalised (see common/sky.py)
        dirs = rays_d / rays_d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        bg = sky(dirs)
    rgb_bg = (weights[..., None] * rgb).sum(1) + (1.0 - weights.sum(1, keepdim=True)) * bg
    depth = (weights * t).sum(1)
    return dict(rgb=rgb_bg, acc=weights.sum(1, keepdim=True), depth=depth, weights=weights)


def render_rays(model_coarse, rays_o, rays_d, t0, t1, n_coarse: int = 64,
                n_importance: int = 0, perturb: bool = False, bg=(1.0, 1.0, 1.0),
                model_fine=None, last_dist: float = 0.0, mask_fn=None, sky=None):
    """Two-pass (coarse -> importance) volume rendering.

    ``last_dist`` is the thickness of the final sample.  Default 0: rays are
    clipped to the scene bounding sphere, so there is nothing behind the last
    sample and giving it infinite thickness would turn the sphere into an opaque
    shell the network has to fight against.
    """
    bg = torch.as_tensor(bg, device=rays_o.device, dtype=rays_o.dtype)
    t_c = sample_stratified(t0, t1, n_coarse, perturb)
    out = integrate(model_coarse, rays_o, rays_d, t_c, bg, last_dist=last_dist,
                    mask_fn=mask_fn, sky=sky)

    if n_importance <= 0:
        out["rgb_coarse"] = out["rgb"]
        out["weights_coarse"] = out["weights"]
        return out

    model_fine = model_fine or model_coarse
    with torch.no_grad():
        mid = 0.5 * (t_c[:, 1:] + t_c[:, :-1])
        t_mid = sample_pdf(mid, out["weights"][:, :-1], n_importance, det=not perturb)
    t_all = torch.cat([t_c, t_mid], -1).sort(-1).values
    out_fine = integrate(model_fine, rays_o, rays_d, t_all, bg, last_dist=last_dist,
                         mask_fn=mask_fn, sky=sky)
    out_fine["rgb_coarse"] = out["rgb"]
    out_fine["weights_coarse"] = out["weights"]
    return out_fine


@torch.no_grad()
def render_frame(model_coarse, c2w, K, height, width, near, far,
                 n_coarse=64, n_importance=0, bg=(1, 1, 1),
                 center=None, radius=None, chunk: int = 16384, model_fine=None,
                 mask_fn=None, prior=None, sky=None):
    """Render one full image (rays are chunked to bound memory)."""
    from common.torch_utils import rays_for_frame, sphere_clip

    o, d = rays_for_frame(c2w, K, height, width)
    o, d = o.reshape(-1, 3), d.reshape(-1, 3)
    if center is not None and radius is not None:
        t0, t1 = sphere_clip(o, d, center, radius, near, far)
    else:
        t0 = torch.full((len(o),), near, device=o.device, dtype=o.dtype)
        t1 = torch.full((len(o),), far, device=o.device, dtype=o.dtype)
    if prior is not None:
        # *must* match training: sampling restricted to the same cylinder, else
        # the fixed sample budget is spread over the whole bounding sphere
        t0, t1 = prior.clip(o, d, t0, t1)
        mask_fn = prior.mask_fn

    outs = []
    for s in range(0, len(o), chunk):
        out = render_rays(model_coarse, o[s:s + chunk], d[s:s + chunk],
                          t0[s:s + chunk], t1[s:s + chunk], n_coarse, n_importance,
                          perturb=False, bg=bg, model_fine=model_fine,
                          mask_fn=mask_fn, sky=sky)
        outs.append(out["rgb"])
    return torch.cat(outs, 0).reshape(height, width, 3)
