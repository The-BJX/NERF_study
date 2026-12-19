"""Rebuild the paired-view and virtual evidence panels without using a GPU."""

from pathlib import Path as P
from PIL import Image
import json
from report import plt, load, save, names


def get(s, m):
    return next(
        (
            r
            for r in (
                json.loads(p.read_text())
                for p in P("results/metrics").glob(f"{s}-{m}-128-3000-*.json")
            )
            if r["status"] == "done"
        ),
        None,
    )


fig, ax = plt.subplots(2, 5, figsize=(11, 5.2))
for row, (s, q) in enumerate([("lego", "lego_high"), ("newcap", "newcap_v1")]):
    a = get(s, "hash")
    b = get(q, "hash")
    ids = sorted(
        set(v["index"] for v in a["views"]) & set(v["index"] for v in b["views"])
    )
    i = ids[0]
    gt = load(a, i, "gt")
    f = load(a, i, "rgb")
    g = load(b, i, "rgb")
    for j, (item, title) in enumerate(
        zip(
            [gt, f, g, abs(gt - f).mean(2), abs(gt - g).mean(2)],
            [
                "Photograph" if row else "Reference",
                "Standard fit",
                "Low-only fit",
                "Standard error",
                "Low-only error",
            ],
        )
    ):
        k = ax[row, j]
        k.imshow(item, cmap="inferno", vmin=0, vmax=0.5)
        k.set_title(title, fontsize=10)
        k.set_xticks([])
        k.set_yticks([])
    ax[row, 0].set_ylabel(s + " · " + str(i))
fig.suptitle("BJX hash field   /   same held-out camera   /   mean RGB error 0–0.5")
save(fig, "matched")
fig, ax = plt.subplots(4, 5, figsize=(11, 10))
for j, m in enumerate(["graph", "hash", "kp", "classic"]):
    r = get("newcap", m)
    for i, e in enumerate([10, 20, 30, 45, 60]):
        a = ax[j, i]
        a.imshow(Image.open(P("results/videos", r["id"], f"{36 * i:03d}.png")))
        a.set_xticks([])
        a.set_yticks([])
        if j == 0:
            a.set_title(str(e) + "°")
    ax[j, 0].set_ylabel(names[m])
fig.suptitle("Virtual elevations   /   fixed azimuth   /   no ground truth")
save(fig, "virtual")
fig, ax = plt.subplots(2, 5, figsize=(11, 5))
for row, s in enumerate(["lego", "newcap"]):
    g = get(s, "graph")
    b = get(s, "hash")
    i = g["views"][0]["index"]
    for j, (r, k, title) in enumerate(
        [
            (g, "gt", "Reference"),
            (g, "rgb", "Graphdeco"),
            (g, "alpha", "Splat opacity"),
            (b, "rgb", "BJX hash"),
            (b, "alpha", "Ray opacity"),
        ]
    ):
        a = ax[row, j]
        a.imshow(load(r, i, k), cmap="gray", vmin=0, vmax=1)
        a.set_xticks([])
        a.set_yticks([])
        if row == 0:
            a.set_title(title, fontsize=10)
    ax[row, 0].set_ylabel(s + " · " + str(i))
fig.suptitle("Appearance and opacity   /   white background   /   opacity from 0 to 1")
save(fig, "opacity")
