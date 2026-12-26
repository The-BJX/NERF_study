"""Fixed validation views for comparison GIFs. No test views or optimization."""
from pathlib import Path

import torch as t
from PIL import Image

from run import write


INTERVAL = 50


@t.no_grad()
def save_frame(scene, folder: Path, step: int, series="adaptation", mode="target"):
    data = scene.D
    index = data.ids["val"][0]
    dest = folder / "snapshots" / series
    dest.mkdir(parents=True, exist_ok=True)
    camera = dest / "camera.json"
    if not camera.exists():
        write(camera, dict(
            interval=INTERVAL, mode=mode, split="val", index=index,
            frame=data.frames[index]["id"], width=data.w, height=data.h,
            K=data.K.tolist(), c2w=data.C[index].tolist(), background="white",
        ))
    # The inference path uses deterministic rays and no jitter. Keep future
    # stochastic renderers from advancing the training sampler's RNG.
    with t.random.fork_rng(devices=[data.C.device.index]):
        rgb = scene.render(data.C[index])[0]
        pixels = (rgb.clamp(0, 1)*255).round().byte().cpu().numpy()
    path = dest / f"{step:06d}.png"
    tmp = path.with_suffix(".tmp")
    Image.fromarray(pixels).save(tmp, format="PNG", compress_level=1)
    tmp.replace(path)
