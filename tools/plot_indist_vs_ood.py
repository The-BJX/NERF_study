"""Plot in-distribution PSNR against the out-of-distribution (elevation) metrics.

Each model is a point: x = test PSNR (a model that saw the training elevation),
y = polar leak_acc (opacity left in empty space at 60->5 deg, want low) and
the marker colour/size shows the silhouette IoU.  A model can win on x and lose
on y - that is the whole point of the figure.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PSNR = {
    "12k_white": 27.78, "12k_white_prior": 29.58, "12k_sky": 29.90,
    "12k_sky_prior": 31.55, "12k_white_al003": 27.77, "12k_sky_al003": 29.84,
    "60k_sky_prior": 34.24, "nf_white": 24.35, "nf_sky": 27.77,
    "nf_sky_prior": 27.97, "nf_sky_prior30k": 29.85, "3dgs_sky": 32.93,
}
FAMILY = {"ngp": "tab:blue", "nf": "tab:orange", "3dgs": "tab:green"}


def family(tag):
    if tag.startswith("nf_"):
        return "nf"
    if tag.startswith("3dgs"):
        return "3dgs"
    return "ngp"


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for f in sorted(glob.glob(r"C:\codes\NERF_study\_scratch_real\oodmetrics\*.npz")):
    tag = os.path.basename(f)[4:-4]
    d = np.load(f)
    o, i = d["ood"], d["indist"]
    x = PSNR.get(tag, np.nan)
    axes[0].scatter(x, o[:, 0].mean(), s=60, color=FAMILY[family(tag)], alpha=0.85)
    axes[0].annotate(tag, (x, o[:, 0].mean()), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    axes[1].scatter(x, o[:, 3].mean(), s=60, color=FAMILY[family(tag)], alpha=0.85)
    axes[1].annotate(tag, (x, o[:, 3].mean()), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")

axes[0].set_xlabel("in-distribution test PSNR (dB)")
axes[0].set_ylabel("polar leak_acc  (want low)")
axes[0].set_title("In-dist precision vs OOD cleanliness")
axes[1].set_xlabel("in-distribution test PSNR (dB)")
axes[1].set_ylabel("polar silhouette IoU  (want high)")
axes[1].set_title("In-dist precision vs OOD shape agreement")
for ax in axes:
    ax.grid(alpha=0.3)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n)
           for n, c in FAMILY.items()]
axes[0].legend(handles=handles, fontsize=8)
fig.tight_layout()
out = r"C:\codes\NERF_study\_frames\insdist_vs_ood.png"
fig.savefig(out, dpi=130)
print("wrote", out)
