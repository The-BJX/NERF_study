"""CPU only. Regenerate after any interrupted batch."""

import json
import csv
from pathlib import Path as P
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

out = P("results/figures")
names = {
    "ku": "K-Planes†",
    "tu": "Tri-MipRF†",
    "ru": "Rip-NeRF†",
    "nu": "NeuRBF†",
    "hash": "BJX hash",
    "graph": "Graphdeco",
    "kp": "K-plane*",
    "tri": "Tri-mip*",
    "rip": "Rip-map*",
    "rbf": "VM+RBF*",
    "classic": "BJX NeRF",
    "nv": "NVlabs",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_table(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(r, i, name):
    return (
        np.asarray(Image.open(P("results/images", r["id"], str(i), name + ".png")))
        / 255
    )


def geometry(r, i, m):
    p = P("results/images", r["id"], str(i), "geom.npz")
    with np.load(p) as g:
        z = g["depth"]
        o = g["opacity"]
    h, w = o.shape
    yy, xx = np.mgrid[:h, :w]
    x = ((xx + 0.5) * m["width"] / w - m["cx"]) / m["fx"]
    y = ((yy + 0.5) * m["height"] / h - m["cy"]) / m["fy"]
    ray = np.stack([x, y, np.ones_like(y)], -1)
    if r["config"]["method"] not in ["graph", "nv"]:
        z = z / np.linalg.norm(ray, axis=2)
    return z, o, ray


def proxy(a, b, A, B, K):
    rgb, z, o, rays = a
    rgb2, z2, o2, _ = b
    xyz = (rays * z[..., None]) @ A[:3, :3].T + A[:3, 3]
    cam = (xyz - B[:3, 3]) @ B[:3, :3]
    q = cam @ K.T
    h, w = z.shape
    u, v = (q[..., :2] / np.maximum(q[..., 2:], 1e-8)).astype(int).transpose(2, 0, 1)
    valid = (o > 0.5) & (q[..., 2] > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u = u.clip(0, w - 1)
    v = v.clip(0, h - 1)
    valid &= (o2[v, u] > 0.5) & (abs(z2[v, u] - cam[..., 2]) < 0.05 * cam[..., 2])
    if not valid.any():
        return np.nan, 0.0
    return abs(rgb - rgb2[v, u])[valid].mean(), valid.sum() / max((o > 0.5).sum(), 1)


def Kmat(m, w, h):
    return np.diag([w / m["width"], h / m["height"], 1]) @ np.array(
        [[m["fx"], 0, m["cx"]], [0, m["fy"], m["cy"]], [0, 0, 1]]
    )


def cross(r, m):
    p = P("experiments", r["id"] + "-cross.json")
    if p.exists():
        return json.loads(p.read_text())
    ids = [v["index"] for v in r["views"]]
    poses = np.array([m["frames"][i]["c2w"] for i in ids])
    data = [(load(r, i, "rgb"), *geometry(r, i, m)) for i in ids]
    values = []
    for n, A in enumerate(poses):
        dist = np.linalg.norm(poses[:, :3, 3] - A[:3, 3], axis=1)
        dist[n] = np.inf
        j = dist.argmin()
        values.append(proxy(data[n], data[j], A, poses[j], Kmat(m, *r["resolution"])))
    res = [float(v) if np.isfinite(v) else None for v in np.nanmean(values, axis=0)]
    p.write_text(json.dumps(res))
    return res


def comparison(s, rs, m):
    i = rs[0]["views"][0]["index"]
    gt = load(rs[0], i, "gt")
    fig, axs = plt.subplots(len(rs), 6, figsize=(11, 2 * len(rs)), squeeze=False)
    h, w = gt.shape[:2]
    sl = np.s_[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4]
    for j, r in enumerate(rs):
        rgb = load(r, i, "rgb")
        z, o, _ = geometry(r, i, m)
        z[o <= 0.5] = np.nan
        for k, (a, arr, title) in enumerate(
            zip(
                axs[j],
                [gt, rgb, rgb[sl], abs(gt - rgb).mean(-1), z, o],
                [
                    "Reference",
                    "Prediction",
                    "Center ×2",
                    "Mean |Δ|",
                    "Camera Z",
                    "Opacity",
                ],
            )
        ):
            if k < 3:
                a.imshow(arr, interpolation="nearest")
            else:
                low, high = (
                    ([0.16, 0.4] if m["name"] in ["pos3b", "newcap"] else [2, 6])
                    if k == 4
                    else (0, 0.5 if k == 3 else 1)
                )
                a.imshow(
                    arr, cmap=["inferno", "viridis", "gray"][k - 3], vmin=low, vmax=high
                )
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_title(title, fontsize=10)
        axs[j, 0].set_ylabel(names[r["config"]["method"]], fontsize=9)
    fig.suptitle(
        s
        + "   /   "
        + rs[0]["views"][0]["id"]
        + "   /   * modified representation   † upstream field",
        fontsize=11,
    )
    save(fig, s + "-comparison")


def curves(s, rs):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    a, b, c, d = axes.flat
    for r in rs:
        label = names[r["config"]["method"]]
        h = r["history"]
        x = [v["seconds"] for v in h]
        color = a.plot(x, [v["loss"] for v in h], label=label, lw=1)[0].get_color()
        val = [v for v in h if "val_psnr" in v]
        if val:
            b.plot(
                [v["seconds"] for v in val],
                [v["val_psnr"] for v in val],
                ".-",
                color=color,
            )
        c.scatter(r["seconds"], r["metrics"]["psnr"], color=color)
        d.scatter(
            [v["elevation"] for v in r["views"]],
            [v["psnr"] for v in r["views"]],
            s=6,
            color=color,
            alpha=0.65,
        )
    a.set_yscale("log")
    a.legend(fontsize=7, ncol=2)
    for ax, x, y in zip(
        axes.flat,
        ["Training (s)"] * 3 + ["Elevation (°)"],
        [
            "Batch loss (different objectives)",
            "Validation view PSNR (dB)",
            "Test PSNR (dB)",
            "Test view PSNR (dB)",
        ],
    ):
        ax.set(xlabel=x, ylabel=y)
        ax.grid(alpha=0.2)
    if not b.lines:
        b.text(0.5, 0.5, "No validation split", ha="center")
    fig.suptitle(
        s + "   /   reduced runs · * modified representation   † upstream field"
    )
    save(fig, s + "-curves")


def main():
    P("experiments").mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    reg = [
        json.loads(p.read_text()) for p in sorted(P("results/metrics").glob("*.json"))
    ]
    P("experiments/registry.json").write_text(
        json.dumps(
            [
                {k: v for k, v in r.items() if k not in ["views", "history"]}
                for r in reg
            ],
            indent=1,
        )
    )
    rows = []
    matched = []
    for s in sorted(set(r["config"]["split"] for r in reg)):
        rs = [
            r
            for r in reg
            if not r["config"].get("budget")
            and r["config"]["split"] == s
            and r["status"] == "done"
            and "metrics" in r
            and r["config"]["steps"] == 3000
        ]
        if not rs:
            continue
        m = json.loads(
            P("datasets/processed", s.split("_")[0], "meta.json").read_text()
        )
        marker = P("experiments", s + "-plots.json")
        key = [r["id"] for r in rs]
        if (
            not marker.exists()
            or json.loads(marker.read_text()) != key
            or not (out / (s + "-comparison.png")).exists()
        ):
            comparison(s, rs, m)
            curves(s, rs)
            marker.write_text(json.dumps(key))
        for r in rs:
            method = r["config"]["method"]
            v, cov = cross(r, m)
            rows.append(
                dict(
                    split=s,
                    method=names[method],
                    n=len(r["views"]),
                    **r["metrics"],
                    cross_mae=v,
                    coverage=cov,
                    **{
                        k: r.get(k)
                        for k in [
                            "seconds",
                            "peak_mb",
                            "parameters",
                            "model_bytes",
                            "checkpoint_bytes",
                        ]
                    },
                )
            )
            if "_" in s:
                for base in reg:
                    if (
                        base["config"]["split"] != s.split("_")[0]
                        or base["config"]["method"] != method
                        or base["config"]["steps"] != 3000
                        or "views" not in base
                    ):
                        continue
                    a, b = [{v["id"]: v for v in x["views"]} for x in [base, r]]
                    ids = sorted(a.keys() & b.keys())
                    for k in ["psnr", "fg_psnr", "lpips", "iou", "leak"]:
                        matched.append(
                            dict(
                                split=s,
                                method=names[method],
                                n=len(ids),
                                metric=k,
                                standard=np.mean([a[i][k] for i in ids]),
                                limited=np.mean([b[i][k] for i in ids]),
                            )
                        )
    render_table(rows, "results/summary.csv")
    render_table(matched, "results/matched.csv")
    print("Scored", len(rows), "runs")


if __name__ == "__main__":
    main()
    from status import collect

    collect()
