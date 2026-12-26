if __name__ == "__main__":
    from slot import acquire

    gpu_slot = acquire()
"""Native pyngp adapter. The training manifest contains training frames only."""
import sys
import argparse
import background
import subprocess
import traceback
import json
import math
import shutil
from pathlib import Path as P
import numpy as np
import torch as t
import psutil
from PIL import Image
from types import SimpleNamespace
from run import Data, write, sync, tensor

root = P("repos/instant-ngp").resolve()
sys.path.insert(0, str(P("environments/ngp").resolve()))


class Native:
    def __init__(self, a, D, ck):
        import pyngp as ngp

        self.D = D
        self.scale = 1 / float((D.hi - D.lo).max())
        self.offset = (0.5 - D.mid.cpu().numpy() * self.scale).tolist()
        k = D.K.cpu().numpy()
        self.k = k
        frames = []
        for i in D.ids["train"]:
            f = ck / f"{i}.png"
            if not f.exists():
                rgb, mask = D.image(i, "train")
                if getattr(a, "random_bg", False):
                    # pyngp loads straight sRGB + alpha and composites internally.
                    alpha = mask.unsqueeze(-1)
                    straight = background.foreground(rgb, alpha) / alpha.clamp_min(1/255)
                    rgb = t.cat([straight, alpha], dim=-1)
                Image.fromarray((rgb.cpu().numpy() * 255).round().astype("uint8")).save(f)
            frames.append(
                dict(file_path=f.name, transform_matrix=self.pose(D.C[i]).tolist())
            )
        tf = ck / "transforms.json"
        write(
            tf,
            dict(
                w=D.w,
                h=D.h,
                fl_x=float(k[0, 0]),
                fl_y=float(k[1, 1]),
                cx=float(k[0, 2]),
                cy=float(k[1, 2]),
                scale=self.scale,
                offset=self.offset,
                aabb_scale=1,
                frames=frames,
            ),
        )
        b = self.b = ngp.Testbed(ngp.TestbedMode.Nerf)
        b.load_training_data(str(tf.resolve()))
        assert b.nerf.training.n_images_for_training == len(frames)
        D.log_frames("native_manifest", D.ids["train"])
        b.reload_network_from_file(str(root / "configs/nerf/base.json"))
        b.nerf.training.random_bg_color = False
        b.background_color = [1.0, 1.0, 1.0, 1.0]
        b.snap_to_pixel_centers = True
        b.nerf.training.snap_to_pixel_centers = True
        b.fov_axis = 0
        b.relative_focal_length = [float(k[0, 0]) / D.w, float(k[1, 1]) / D.w]
        b.screen_center = [1 - float(k[0, 2]) / D.w, 1 - float(k[1, 2]) / D.h]
        b.nerf.render_min_transmittance = 1e-4

    def pose(self, C):
        return C.cpu().numpy() @ np.diag([1.0, -1.0, -1.0, 1.0])

    def render(self, C):
        b = self.b
        b.set_nerf_camera_matrix(self.pose(C)[:3].astype("float32"))
        b.background_color = [0.0, 0.0, 0.0, 0.0]
        rgba, z = b.render_with_depth(self.D.w, self.D.h, 1, True)
        b.background_color = [1.0, 1.0, 1.0, 1.0]
        v = tensor(rgba)
        a = v[..., 3].clamp(0, 1)
        rgb = (v[..., :3] + 1 - a[..., None]).clamp(0, 1)
        return (
            t.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055),
            a,
            tensor(z) / self.scale,
        )


def verified(ck):
    import gzip, msgpack

    def params(name):
        with gzip.open(ck / name) as f:
            s = msgpack.unpackb(f.read(), strict_map_key=False)["snapshot"]
        x = np.frombuffer(s["params_binary"], np.float16)
        assert np.isfinite(x).all()
        return x

    assert np.any(params("100.ingp") != params("start.ingp"))
    return True


def fit(a, r, p):
    D = Data(a)
    ck = P(r["checkpoint"])
    ck.mkdir(exist_ok=True, parents=True)
    if getattr(a, "random_bg", False):
        D.trace = ck / "frame_loads.jsonl"
    M = Native(a, D, ck)
    b = M.b
    f = ck / "resume.ingp"
    if f.exists():
        b.load_snapshot(str(f.resolve()))
    else:
        b.save_snapshot(str((ck / "start.ingp").resolve()), False)
    hist = r.get("history", [])
    elapsed = r.get("seconds", 0)
    start = sync()
    while b.training_step < a.steps and (not a.budget or elapsed < a.budget):
        old = b.training_step
        if getattr(a, "random_bg", False):
            # The native random_bg_color switch draws per ray, not per batch.
            b.nerf.training.random_bg_color = False
            b.background_color = [*background.color(a.seed, old + 1), 1.0]
        b.train(a.batch)
        k = b.training_step
        if getattr(a, "random_bg", False) and k != old + 1:
            raise RuntimeError("Expected exactly one optimizer update per background")
        assert k > old and math.isfinite(b.loss)
        stop = a.budget and elapsed + sync() - start >= a.budget
        if stop or k % 50 == 0 or k == 1:
            hist.append(
                dict(
                    step=k,
                    seconds=elapsed + sync() - start,
                    loss=b.loss,
                    device_used_mb=(t.cuda.mem_get_info()[1] - t.cuda.mem_get_info()[0])
                    / 2**20,
                    free_ram_mb=psutil.virtual_memory().available / 2**20,
                    free_disk_gb=shutil.disk_usage(".").free / 2**30,
                )
            )
        if stop or k in [100, 300, 1000, 3000, 6000, 12000, a.steps]:
            elapsed += sync() - start
            b.save_snapshot(str((ck / f"{k}.ingp").resolve()), False)
            b.save_snapshot(str((ck / "next.ingp").resolve()), True)
            (ck / "next.ingp").replace(f)
            if D.ids["val"]:
                i = D.ids["val"][0]
                rgb = M.render(D.C[i])[0]
                hist[-1]["val_psnr"] = float(
                    -10 * t.log10((rgb - D.image(i, "val")[0]).square().mean())
                )
                Image.fromarray((rgb.cpu().numpy() * 255).round().astype("uint8")).save(
                    ck / f"val{k}.png"
                )
            r.update(
                history=hist,
                seconds=elapsed,
                step=k,
                parameters=b.n_params(),
                resolution=[D.w, D.h],
                n_train=len(D.ids["train"]),
                n_test=len(D.ids["test"]),
                device_used_peak_mb=max(h["device_used_mb"] for h in hist),
                model_bytes=(ck / f"{k}.ingp").stat().st_size,
                checkpoint_bytes=f.stat().st_size,
            )
            write(p, r)
            print(k, hist[-1], flush=True)
            start = sync()
    r["update_verified"] = verified(ck)
    shutil.copyfile(ck / f"{b.training_step}.ingp", ck / "model.ingp")
    if a.steps > 300:
        from score import evaluate

        evaluate(D, M, r)
    r["status"] = "done"
    write(p, r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("steps", type=int)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--random-bg", action="store_true")
    opts = parser.parse_args()
    a = SimpleNamespace(
        method="nv",
        split=opts.split,
        steps=opts.steps,
        batch=65536,
        seed=1337,
        width=128,
        budget=opts.budget,
        random_bg=opts.random_bg,
    )
    id = f"{a.split}-nv-128-{a.steps}-1337-65536"
    if a.budget:
        id += f"-{a.budget}s"
    id, metrics_dir = background.configure(a, id)
    p = metrics_dir / (id + ".json")
    r = json.loads(p.read_text()) if p.exists() else {}
    if r.get("status") == "done":
        sys.exit()
    r.update(
        id=id,
        hardware=t.cuda.get_device_name(),
        command="environments/core/Scripts/python.exe " + " ".join(sys.argv),
        evaluation="automatic",
        repository="instant-ngp",
        commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        config=vars(a),
        checkpoint="checkpoints/" + id,
        status="running",
        failure=None,
    )
    write(p, r)
    try:
        fit(a, r, p)
    except Exception:
        r.update(status="failed", failure=traceback.format_exc())
        write(p, r)
        raise
