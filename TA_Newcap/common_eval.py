import torch as t, json, math, itertools, random
import torch.nn.functional as F
from pathlib import Path
from statistics import mean
from torch_utils import rays_for_frame, sphere_clip
from skimage.metrics import structural_similarity


def angle(seed, k):
    return random.Random(f"jitter:{seed}:{k}").uniform(-math.pi / 12, math.pi / 12)


@t.no_grad()
def hull(d, indices):
    # Carve a 96^3 volume using only the training silhouettes.
    n = 96
    axis = (t.arange(n, device="cuda") + 0.5) / n
    x = (
        t.stack(t.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        * (d.hi - d.lo)
        + d.lo
    )
    bad = t.zeros(len(x), device="cuda")
    for i in d.ids["train"]:
        C = d.C[i]
        uv = (x - C[:3, 3]) @ C[:3, :3] @ d.K.T
        u, v = (uv[:, :2] / uv[:, 2:].clamp_min(1e-6)).floor().long().T
        inside = (uv[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < d.w) & (v < d.h)
        mask = F.max_pool2d(d.image(i, "train")[1][None, None], 3, 1, 1)[0, 0]
        bad += inside & (mask[v.clamp(0, d.h - 1), u.clamp(0, d.w - 1)] < 0.5)
    vox = bad <= 1
    assert 0 < vox.float().mean() < 0.99
    result = {}
    for i in indices:
        o, r = [a.reshape(-1, 3) for a in rays_for_frame(d.C[i], d.K, d.h, d.w)]
        a, b = sphere_clip(o, r, d.mid, d.rad, d.m["near"], d.m["far"])
        z = t.lerp(
            a.reshape(-1, 1), b.reshape(-1, 1), t.linspace(0, 1, 192, device="cuda")
        )
        idx = (
            (((o[:, None] + r[:, None] * z[:, :, None] - d.lo) / (d.hi - d.lo)) * n)
            .floor()
            .long()
        )
        valid = ((idx >= 0) & (idx < n)).all(-1)
        x1, y1, z1 = idx.clamp_(0, n - 1).unbind(-1)
        result[i] = (valid & vox[(x1 * n + y1) * n + z1]).any(1).reshape(d.h, d.w)
        assert result[i].any()
    return result


@t.no_grad()
def evaluate(m, masks, role, meta, p):
    d = m.D
    views = []
    for i, keep in masks.items():
        rgb, op, _ = m.render(d.C[i])
        gt, mask = d.image(i, role)
        fg = mask > 0.5
        for h in (0, 1):
            a = op * keep if h else op
            y = t.where(keep[..., None], rgb, 1.0) if h else rgb
            e = (gt - y).square().mean(-1)

            def db(v):
                return float(-10 * v.mean().clamp_min(1e-12).log10())

            views.append(
                dict(
                    index=i,
                    hull=h,
                    fg=db(e[fg]),
                    psnr=db(e),
                    iou=float(((a > 0.5) & fg).sum() / ((a > 0.5) | fg).sum()),
                    leak=float(a[~fg].mean()),
                    ssim=float(
                        structural_similarity(
                            gt.cpu().numpy(),
                            y.cpu().numpy(),
                            channel_axis=2,
                            data_range=1,
                            gaussian_weights=True,
                            use_sample_covariance=False,
                        )
                    ),
                )
            )
    rows = [
        dict(
            **meta,
            hull=h,
            **{
                k: mean(v[k] for v in views if v["hull"] == h)
                for k in ["fg", "psnr", "iou", "leak", "ssim"]
            },
        )
        for h in (0, 1)
    ]
    f = p / "result.json"
    tmp = p / "pending.json"
    tmp.write_text(
        json.dumps(dict(rows=rows, views=views, ids=d.ids, role=role), allow_nan=False)
    )
    tmp.replace(f)
    print(p, rows[0]["fg"], rows[1]["fg"], flush=True)
