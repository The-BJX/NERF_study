"""3D Gaussian Splatting parameters (Kerbl et al., SIGGRAPH 2023).

Per-Gaussian parameters, matching the reference implementation:
  * xyz             (N,3) world position
  * log scale       (N,3) anisotropic, exp() at render time
  * quaternion      (N,4) wxyz, normalised at render time
  * opacity logit   (N,1)
  * SH coefficients (N, (deg+1)^2, 3)

Densification/pruning rewrites the parameter *data* in place (same Parameter
objects) so the Adam state can be carried over by ``resize_optimizer`` - a full
optimizer rebuild every 100 iterations would throw away all momentum.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
         0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435)
PARAMS = ("xyz", "log_scale", "quat", "opacity", "sh")


def eval_sh(sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """sh: (N,C,3) coefficients, dirs: (N,3) unit vectors -> (N,3) colour."""
    result = SH_C0 * sh[:, 0]
    if sh.shape[1] > 1:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        result = result - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if sh.shape[1] > 4:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (result
                      + SH_C2[0] * xy * sh[:, 4]
                      + SH_C2[1] * yz * sh[:, 5]
                      + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
                      + SH_C2[3] * xz * sh[:, 7]
                      + SH_C2[4] * (xx - yy) * sh[:, 8])
            if sh.shape[1] > 9:
                result = (result
                          + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9]
                          + SH_C3[1] * xy * z * sh[:, 10]
                          + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
                          + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                          + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
                          + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                          + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return result


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """q: (N,4) wxyz (not necessarily normalised) -> (N,3,3)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1)
    return R.reshape(-1, 3, 3)


class GaussianModel(nn.Module):
    def __init__(self, xyz: torch.Tensor, colors: torch.Tensor, sh_degree: int = 3,
                 scene_extent: float = 2.0, init_scale: float | None = None,
                 init_opacity: float = 0.1):
        super().__init__()
        n = xyz.shape[0]
        self.sh_degree = sh_degree
        self.n_coeffs = (sh_degree + 1) ** 2
        scale = init_scale if init_scale is not None else 0.01 * scene_extent

        self.xyz = nn.Parameter(xyz.float().clone())
        self.log_scale = nn.Parameter(torch.full((n, 3), math.log(scale)))
        self.quat = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1))
        self.opacity = nn.Parameter(torch.full((n, 1), math.log(init_opacity / (1 - init_opacity))))
        sh = torch.zeros(n, self.n_coeffs, 3)
        sh[:, 0] = ((colors.float() - 0.5) / SH_C0).clamp(-3.0, 3.0)
        self.sh = nn.Parameter(sh)

    # ------------------------------------------------------------------ helpers
    @property
    def n(self) -> int:
        return self.xyz.shape[0]

    def scaling(self) -> torch.Tensor:
        return torch.exp(self.log_scale)

    def rotation(self) -> torch.Tensor:
        return quat_to_rotmat(self.quat)

    def opacity_val(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity)

    def covariance3d(self) -> torch.Tensor:
        R = self.rotation()
        s2 = torch.exp(2.0 * self.log_scale)
        M = R * s2[:, None, :]
        return M @ R.transpose(1, 2)

    def colors(self, cam_center: torch.Tensor) -> torch.Tensor:
        d = self.xyz - cam_center
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (eval_sh(self.sh, d) + 0.5).clamp(0.0, 1.0)

    def extra_repr(self):
        return f"n={self.n}, sh_degree={self.sh_degree}"

    # ------------------------------------------------------- structural edits
    @torch.no_grad()
    def load_tensors(self, tensors: dict[str, torch.Tensor]):
        """Replace the parameters with new tensors.

        New ``Parameter`` objects are created on purpose: assigning
        ``param.data`` in place leaves autograd metadata stale in recent PyTorch
        versions (SigmoidBackward then validates against the *old* shape).
        """
        for k in PARAMS:
            setattr(self, k, nn.Parameter(tensors[k].detach().clone().contiguous()))

    @torch.no_grad()
    def reset_opacity(self, value: float = 0.01):
        logit = math.log(value / (1 - value))
        self.opacity.data.fill_(logit)

    @torch.no_grad()
    def densify_tensors(self, grads: torch.Tensor, extent: float,
                        percent_dense: float = 0.01, grad_threshold: float = 2e-4,
                        max_gaussians: int = 300_000, min_opacity: float = 0.005,
                        max_world_scale: float = 0.2):
        """Return new parameter tensors after prune + clone + split.

        ``grads`` is the per-Gaussian screen-space gradient magnitude (already
        normalised to roughly NDC units).  Also returns the keep-mask of the old
        Gaussians so the optimiser state can be sliced the same way.
        """
        device = self.xyz.device
        opacity = self.opacity_val().squeeze(-1)
        max_scale = self.scaling().max(dim=-1).values
        keep = (opacity > min_opacity) & (max_scale < max_world_scale * extent)

        g = grads.reshape(-1).abs()
        high = (g > grad_threshold) & keep
        clone_mask = high & (max_scale <= percent_dense * extent)
        split_mask = high & (max_scale > percent_dense * extent)

        keep_idx = keep.nonzero(as_tuple=True)[0]
        tensors = {k: getattr(self, k).detach()[keep_idx] for k in PARAMS}

        def append(t: dict[str, torch.Tensor]):
            for k in PARAMS:
                tensors[k] = torch.cat([tensors[k], t[k]], 0)

        if clone_mask.any():
            idx = clone_mask.nonzero(as_tuple=True)[0]
            append({k: getattr(self, k).detach()[idx] for k in PARAMS})

        if split_mask.any() and self.n < max_gaussians:
            idx = split_mask.nonzero(as_tuple=True)[0]
            sub = {k: getattr(self, k).detach()[idx] for k in PARAMS}
            cov = self.covariance3d()[idx]
            L = torch.linalg.cholesky(cov + 1e-9 * torch.eye(3, device=device))
            sub["xyz"] = sub["xyz"] + (L @ torch.randn(len(idx), 3, 1, device=device)).squeeze(-1)
            sub["log_scale"] = sub["log_scale"] - math.log(1.6)
            append(sub)

        total = tensors["xyz"].shape[0]
        if total > max_gaussians:
            sel = torch.randperm(total, device=device)[:max_gaussians]
            tensors = {k: v[sel] for k, v in tensors.items()}
        return tensors, keep


def init_from_points(points: np.ndarray, colors: np.ndarray, scene_extent: float,
                     sh_degree: int = 3, seed: int = 0) -> GaussianModel:
    """One Gaussian per surface sample, isotropic scale from point spacing."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(points), size=min(1024, len(points)), replace=False)
    d = np.linalg.norm(points[sample][:, None] - points[sample][None], axis=-1)
    np.fill_diagonal(d, np.inf)
    init_scale = float(0.7 * np.median(d.min(1)))
    return GaussianModel(torch.from_numpy(points), torch.from_numpy(colors),
                         sh_degree=sh_degree, scene_extent=scene_extent,
                         init_scale=init_scale)


def transfer_optimizer_state(opt: torch.optim.Optimizer, model: "GaussianModel",
                             names: tuple[str, ...], keep_mask: torch.Tensor | None = None):
    """Move Adam state from the old Parameter objects to the resized ones.

    ``opt.param_groups`` must be ordered like ``names`` (xyz, sh, opacity,
    scale, quat - the order used by ``train.build_optimizer``).  Rows of the
    state that were pruned are dropped, appended Gaussians start at zero
    momentum, exactly like the reference 3DGS implementation.
    """
    with torch.no_grad():
        for group, name in zip(opt.param_groups, names):
            old_p = group["params"][0]
            new_p = getattr(model, name)
            state = opt.state.pop(old_p, None)
            if state is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    v = state.get(key)
                    if v is None:
                        continue
                    if keep_mask is not None:
                        v = v[keep_mask]
                    if v.shape[0] < new_p.shape[0]:
                        pad = torch.zeros(new_p.shape[0] - v.shape[0], *v.shape[1:],
                                          device=v.device, dtype=v.dtype)
                        v = torch.cat([v, pad], 0)
                    state[key] = v
                opt.state[new_p] = state
            group["params"][0] = new_p
