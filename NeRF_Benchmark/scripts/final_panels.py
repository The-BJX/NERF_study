"""Reproduce final panels and verify complete test sweeps, including non-pilot groups."""

from pathlib import Path as P
import json
from report import comparison, curves, cross, render_table, names, plt, save, load

records = [json.loads(p.read_text()) for p in P("results/metrics").glob("*.json")]
scene = json.loads(P("datasets/processed/lego/meta.json").read_text())
for tag in ("time", "long"):
    group = [
        r
        for r in records
        if r["config"]["split"] == "lego"
        and r["status"] == "done"
        and r["config"]["steps"] > 3000
        and bool(r["config"].get("budget")) == (tag == "time")
    ]
    group.sort(key=lambda r: -r["metrics"]["psnr"])
    comparison("lego-" + tag, group, scene)
    curves("lego-" + tag, group)
    rows = []
    for r in group:
        v, c = cross(r, scene)
        rows.append(
            dict(
                method=names[r["config"]["method"]],
                steps=r["step"],
                **r["metrics"],
                cross_mae=v,
                coverage=c,
                seconds=r["seconds"],
            )
        )
    render_table(rows, "results/lego-" + tag + ".csv")
fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
for j, split in enumerate(["lego", "lego_high"]):
    rs = [
        r
        for r in records
        if r["config"]["split"] == split and r["config"]["steps"] == 3000
    ]
    for k, m in enumerate(["ref", "nv", "graph", "ru"]):
        r = next(r for r in rs if r["config"]["method"] == ("nv" if m == "ref" else m))
        ax = axes[j, k]
        ax.imshow(load(r, 200, "gt" if m == "ref" else "rgb"))
        if j == 0:
            ax.set_title(names.get(m, "Reference"))
        if k == 0:
            ax.set_ylabel(["Standard", "Low only"][j])
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle(
    "Lego · same high camera · 3,000 updates · † upstream field with adapted trainer"
)
save(fig, "high-evidence")
