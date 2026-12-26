from pathlib import Path as P
import time
import numpy as np
import torch as t
from PIL import Image
from skimage.metrics import structural_similarity
import lpips


def sync():
    t.cuda.synchronize()
    return time.perf_counter()


def png(path, x):
    Image.fromarray((np.clip(x, 0, 1) * 255).round().astype("uint8")).save(path)


@t.no_grad()
def evaluate(D, M, rec):
    root = P("results/images", rec["id"])
    root.mkdir(parents=True, exist_ok=True)
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()

    def net(x):
        return x.permute(2, 0, 1)[None] * 2 - 1

    rows = []
    for _ in range(3):
        M.render(D.C[D.ids["test"][0]])
    for i in D.ids["test"]:
        gt, mask = D.image(i, "test")
        C = D.C[i]
        start = sync()
        rgb, acc, z = M.render(C)
        ms = (sync() - start) * 1000
        lp = float(metric(net(rgb), net(gt)))
        a, b, m, o, d = [v.cpu().numpy() for v in (rgb, gt, mask > 0.5, acc, z)]
        err = (a - b) ** 2
        rows.append(
            dict(
                index=i,
                id=D.frames[i]["id"],
                elevation=D.frames[i]["elevation"],
                ms=ms,
                psnr=float(-10 * np.log10(err.mean())),
                fg_psnr=float(-10 * np.log10(err[m].mean())),
                ssim=float(
                    structural_similarity(
                        a,
                        b,
                        data_range=1,
                        channel_axis=2,
                        gaussian_weights=True,
                        use_sample_covariance=False,
                    )
                ),
                lpips=lp,
                iou=float(((o > 0.5) & m).sum() / ((o > 0.5) | m).sum()),
                leak=float(o[~m].mean()),
            )
        )
        p = root / str(i)
        p.mkdir(exist_ok=True)
        for name, x in [("rgb", a), ("gt", b), ("error", np.abs(a - b)), ("alpha", o)]:
            png(p / (name + ".png"), x)
        np.savez_compressed(p / "geom.npz", depth=d, opacity=o)
    rec["views"] = rows
    rec["metrics"] = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ["ms", "psnr", "fg_psnr", "ssim", "lpips", "iou", "leak"]
    }
    rec["metrics"]["fps"] = 1000 / rec["metrics"]["ms"]
    print(rec["metrics"], flush=True)
