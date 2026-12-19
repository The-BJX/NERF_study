"""Trace validation geometry across stored checkpoints on ten fixed official validation views."""

from slot import acquire

slot = acquire()
import json
from pathlib import Path as P
from types import SimpleNamespace
import torch as t
from run import Data, Field, write
from report import plt, save, names
import numpy as np


@t.no_grad()
def track(r):
    out = P("results/metrics_history", r["id"] + ".json")
    if out.exists():
        return json.loads(out.read_text())
    a = SimpleNamespace(**r["config"])
    D = Data(a)
    ids = D.ids["val"][::10]
    if a.method == "graph":
        from graph import Graph

        M = Graph(a, D)
    elif a.method == "nv":
        from nv import Native

        M = Native(a, D, P(r["checkpoint"]))
    else:
        M = Field(a, D)
    result = []
    for k in [100, 300, 1000, 3000, 6000, 12000, 25000, 30000]:
        f = P(r["checkpoint"], f"{k}.pt")
        if a.method == "nv":
            f = f.with_suffix(".ingp")
        if not f.exists():
            continue
        if a.method == "nv":
            M.b.load_snapshot(str(f.resolve()))
        else:
            state = t.load(f, map_location="cuda", weights_only=False)
        if a.method == "graph":
            g = M.g
            (
                g.active_sh_degree,
                g._xyz,
                g._features_dc,
                g._features_rest,
                g._scaling,
                g._rotation,
                g._opacity,
            ) = state
        else:
            if a.method != "nv":
                M.models.load_state_dict(state)
        values = []
        for i in ids:
            x, o, _ = M.render(D.C[i])
            gt, m = D.image(i)
            m = m > 0.5
            values.append(
                [
                    float(-10 * t.log10((x - gt).square().mean())),
                    float(((o > 0.5) & m).sum() / ((o > 0.5) | m).sum()),
                    float(o[~m].mean()),
                ]
            )
        result.append(
            dict(
                step=k,
                ids=ids,
                psnr=float(np.mean(values, 0)[0]),
                iou=float(np.mean(values, 0)[1]),
                leak=float(np.mean(values, 0)[2]),
            )
        )
    write(out, result)
    return result


fig, axs = plt.subplots(1, 3, figsize=(12, 4))
for p in sorted(P("results/metrics").glob("lego-*.json")):
    r = json.loads(p.read_text())
    a = r["config"]
    if r["status"] != "done" or a.get("budget") or a["steps"] < 6000:
        continue
    rows = track(r)
    print(r["id"], rows[-1], flush=True)
    for ax, k in zip(axs, ["psnr", "iou", "leak"]):
        ax.plot(
            [v["step"] for v in rows],
            [v[k] for v in rows],
            ".-",
            label=names[a["method"]],
        )
        ax.set(xscale="log", xlabel="Updates", ylabel=k)
        ax.grid(alpha=0.2)
if axs[0].lines:
    axs[0].legend(fontsize=8)
    fig.suptitle("Lego · ten fixed validation views · intermediate checkpoints")
    save(fig, "validation-geometry")
