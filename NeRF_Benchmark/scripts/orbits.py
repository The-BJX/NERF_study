if __name__ == "__main__":
    from slot import acquire

    gpu_slot = acquire()
"""Matched camera paths, never use a virtual image as ground truth."""
import numpy as np
import torch as t
import json
import sys
from pathlib import Path as P
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont
from types import SimpleNamespace
from run import Data, Field, tensor, write
from report import names, proxy, Kmat


def cams(D):
    target = np.array(D.m["target"])
    up = np.array([0.0, 0.0, -1.0 if D.real else 1.0])
    radius = np.median(
        np.linalg.norm(D.C[D.ids["train"], :3, 3].cpu().numpy() - target, axis=1)
    )
    for deg in [10, 20, 30, 45, 60] if D.real else [25]:
        b = np.radians(deg)
        for i in range(36):
            a = np.radians(i * 10)
            direction = np.cos(b) * np.array([np.cos(a), np.sin(a), 0]) + np.sin(b) * up
            right = np.cross(-direction, up)
            right /= np.linalg.norm(right)
            c = np.eye(4)
            c[:3, :3] = np.stack([right, np.cross(-direction, right), -direction], -1)
            c[:3, 3] = target + radius * direction
            yield deg, c


@t.no_grad()
def make(r):
    a = SimpleNamespace(**r["config"])
    out = P("results/videos", r["id"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "proxy.json").exists():
        return
    D = Data(a)
    if a.method == "graph":
        from graph import Graph

        M = Graph(a, D)
    elif a.method == "nv":
        from nv import Native

        M = Native(a, D, P(r["checkpoint"]))
        M.b.load_snapshot(str((P(r["checkpoint"]) / "model.ingp").resolve()))
    else:
        M = Field(a, D)
    if a.method != "nv":
        x = t.load(
            P(r["checkpoint"]) / "resume.pt", map_location="cpu", weights_only=False
        )
        M.restore(x["state"])
        del x
    K = Kmat(D.m, D.w, D.h)
    y, x = np.mgrid[: D.h, : D.w]
    rays = np.stack([x + 0.5, y + 0.5, x * 0 + 1], -1) @ np.linalg.inv(K).T
    result = []
    prev = None
    path = list(cams(D))
    for n, (deg, c) in enumerate(path):
        rgb, o, z = [q.cpu().numpy() for q in M.render(tensor(c))]
        if a.method not in ("graph", "nv"):
            z = z / np.linalg.norm(rays, axis=-1)
        data = (rgb, z, o, rays)
        if n % 36:
            err, frac = proxy(prev, data, path[n - 1][1], c, K)
            result.append(
                dict(
                    elevation=deg,
                    index=n,
                    mae=float(err) if np.isfinite(err) else None,
                    coverage=float(frac),
                    silhouette_area=float((o > 0.5).mean()),
                )
            )
        prev = data
        Image.fromarray((rgb * 255).round().astype("uint8")).save(out / f"{n:03d}.png")
    write(out / "path.json", [dict(elevation=d, c2w=c.tolist()) for d, c in path])
    write(out / "proxy.json", result)


def video(s, rs):
    paths = [P("results/videos", r["id"]) for r in rs]
    path = json.loads((paths[0] / "path.json").read_text())
    w, h = rs[0]["resolution"]
    scale = 2
    size = (w * scale * len(rs), h * scale + 46)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    v = ff.write_frames(
        "results/videos/" + s + ".mp4",
        size,
        fps=12,
        codec="libx264",
        quality=8,
        macro_block_size=2,
    )
    v.send(None)
    for i, c in enumerate(path):
        im = Image.new("RGB", size, "#162439")
        g = ImageDraw.Draw(im)
        for j, (r, p) in enumerate(zip(rs, paths)):
            im.paste(
                Image.open(p / f"{i:03d}.png").resize((w * scale, h * scale)),
                (j * w * scale, 46),
            )
            g.text(
                (j * w * scale + 10, 12),
                names[r["config"]["method"]] + "   " + str(c["elevation"]) + "°",
                font=font,
            )
        v.send(np.asarray(im).tobytes())
    v.close()


if __name__ == "__main__":
    # Resolve Graphdeco's utils before any other repository adds its own.
    import graph  # noqa: F401
    for s in sys.argv[1:]:
        rs = [
            json.loads(p.read_text())
            for p in sorted(P("results/metrics").glob(s + "-*-128-3000-*.json"))
            if json.loads(p.read_text())["status"] == "done"
        ]
        for r in rs:
            print(r["id"], flush=True)
            make(r)
            t.cuda.empty_cache()
        if rs:
            video(s, rs)
