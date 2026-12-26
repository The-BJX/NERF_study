"""One process per job. Only indexed training pixels enter fitting."""

if __name__ == "__main__":
    from slot import acquire

    gpu_slot = acquire()
import argparse
import background
import elevation_loss
import sys
import json
import time
import random
import subprocess
import traceback
import os
import shutil
from pathlib import Path as P
import numpy as np
import torch as t
import psutil
from PIL import Image

sys.path.insert(0, "repos/BJX/nerf_lab")
from common.volume import render_rays
from common.torch_utils import rays_for_frame, sphere_clip
from instant_ngp.model import NGPModel
from nerf_classic.model import build_nerf_pair

os.environ["TORCH_HOME"] = str(P("environments/torch").resolve())
t.set_num_threads(3)


def write(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(x, indent=1, allow_nan=False))
    q.replace(p)


def tensor(x):
    return t.as_tensor(x, dtype=t.float32, device="cuda")


def sync():
    t.cuda.synchronize()
    return time.perf_counter()


class Data:
    def __init__(self, a):
        s = json.loads(P("datasets/splits", a.split + ".json").read_text())
        self.root = P("datasets/processed", s["dataset"])
        m = json.loads((self.root / "meta.json").read_text())
        self.m = m
        self.real = s["dataset"] in ["newcap", "pos3b"]
        self.frames = m["frames"]
        self.ids = {k: [x["index"] for x in s[k]] for k in ["train", "val", "test"]}
        assert not (set(self.ids["train"]) & set(self.ids["test"] + self.ids["val"]))
        self.w = a.width
        self.h = round(a.width * m["height"] / m["width"])
        sx, sy = self.w / m["width"], self.h / m["height"]
        self.K = tensor(
            [
                [m["fx"] * sx, 0, m["cx"] * sx],
                [0, m["fy"] * sy, m["cy"] * sy],
                [0, 0, 1],
            ]
        )
        self.C = tensor([f["c2w"] for f in self.frames])
        self.lo, self.hi = tensor(m["bounds_min"]), tensor(m["bounds_max"])
        self.mid = (self.lo + self.hi) / 2
        self.rad = float((self.hi - self.mid).norm())
        self.cache = {}
        self.trace = None

    def log_frames(self, role, indices):
        split = "train" if role in ("init", "native_manifest") else role
        if not set(indices).issubset(self.ids[split]):
            raise ValueError(f"Unexpected {role} camera")
        if self.trace:
            with self.trace.open("a", encoding="utf8") as log:
                log.write(json.dumps([role, [self.frames[i]["id"] for i in indices]]) + "\n")

    def image(self, i, role=None):
        if self.trace and (role is None or i not in self.ids[role]):
            raise ValueError(f"Wrong split for {i} in {role}")
        if i not in self.cache:
            self.cache[i] = tuple(
                tensor(
                    np.array(
                        Image.open(self.root / self.frames[i][key]).resize(
                            (self.w, self.h), Image.Resampling.LANCZOS
                        )
                    )
                )
                / 255
                for key in ["file", "mask"]
            )
            if role:
                self.log_frames(role, [i])
        return self.cache[i]


class Field:
    def __init__(self, a, D):
        self.a, self.D = a, D
        if a.method == "hash":
            model = NGPModel(
                D.lo, D.hi, n_levels=8, log2_hash_size=16, max_res=256
            ).cuda()
            self.models = t.nn.ModuleList([model])
            groups = [
                dict(params=model.grid_parameters(), lr=0.01),
                dict(params=model.net_parameters(), lr=0.001),
            ]
        elif a.method == "classic":
            self.models = t.nn.ModuleList(build_nerf_pair()).cuda()
            groups = [dict(params=self.models.parameters(), lr=0.0005)]
        elif a.method in ["ku", "tu", "ru", "nu"]:
            from original_fields import Original

            self.models = t.nn.ModuleList([Original(a, D)]).cuda()
            groups = self.models[0].groups()
        else:
            from planes import Planes

            self.models = t.nn.ModuleList([Planes(a.method, D)]).cuda()
            groups = [
                dict(params=self.models[0].grids.parameters(), lr=0.01),
                dict(params=self.models[0].decoder.parameters(), lr=0.001),
            ]
        self.opt = t.optim.Adam(groups, betas=(0.9, 0.99), eps=1e-12)
        self.rates = [g["lr"] for g in self.opt.param_groups]

    def rays(self, C, ix=None):
        D = self.D
        o, d = [r.reshape(-1, 3) for r in rays_for_frame(C, D.K, D.h, D.w)]
        if ix is not None:
            o, d = o[ix], d[ix]
        near, far = sphere_clip(o, d, D.mid, D.rad, D.m["near"], D.m["far"])
        return o, d, near, far

    def call(self, o, d, n, f, fit, bg=(1., 1., 1.)):
        self.models[0].origin = o[0]
        return render_rays(
            self.models[0], o, d, n, f, 32, 16, fit, bg=bg, model_fine=self.models[-1]
        )

    def train(self, i, k):
        D = self.D
        for g, r in zip(self.opt.param_groups, self.rates):
            g["lr"] = r * 0.1 ** ((k - 1) / self.a.steps)
        gt, mask = D.image(i, "train")
        fg = t.where(mask.flatten() > 0.5)[0]
        n = self.a.batch // 2
        ix = t.cat(
            [
                fg[t.randint(len(fg), (n,), device="cuda")],
                t.randint(D.w * D.h, (n,), device="cuda"),
            ]
        )
        gt = gt.view(-1, 3)[ix]
        bg = (1., 1., 1.)
        if getattr(self.a, "random_bg", False):
            bg = gt.new_tensor(background.color(self.a.seed, k))
            gt = background.compose(gt, mask.flatten()[ix], bg)
        pred = self.call(*self.rays(D.C[i], ix), True, bg)
        weights = None
        if hasattr(self.a, "row_bias"):
            rows = ix // D.w
            weights = elevation_loss.training_weights(self.a, rows, D.h)[:, None]

        def rgb_loss(rgb):
            error = (rgb - gt).square()
            return error.mean() if weights is None else (weights * error).mean()

        loss = rgb_loss(pred["rgb"])
        if len(self.models) > 1:
            loss = loss + rgb_loss(pred["rgb_coarse"])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return loss.detach()

    def render(self, C):
        D = self.D
        parts = [
            self.call(*rs, False)
            for rs in zip(*(r.split(self.a.chunk) for r in self.rays(C)))
        ]
        rgb, acc, z = [
            t.cat([p[key] for p in parts]).reshape(D.h, D.w, -1)
            for key in ("rgb", "acc", "depth")
        ]
        return rgb.clamp(0, 1), acc[..., 0], (z / acc.clamp_min(1e-6))[..., 0]

    def state(self):
        return self.models.state_dict(), self.opt.state_dict()

    def restore(self, x):
        self.models.load_state_dict(x[0])
        self.opt.load_state_dict(x[1])

    def params(self):
        return list(self.models.parameters())


def run(a, rec, p):
    random.seed(a.seed)
    t.manual_seed(a.seed)
    np.random.seed(a.seed)
    D = Data(a)
    ck = P(rec["checkpoint"])
    ck.mkdir(exist_ok=True, parents=True)
    if getattr(a, "random_bg", False) or hasattr(a, "row_bias"):
        D.trace = ck / "frame_loads.jsonl"
    if a.method == "graph":
        from graph import Graph

        M = Graph(a, D)
    else:
        M = Field(a, D)
    rec.update(
        resolution=[D.w, D.h],
        n_train=len(D.ids["train"]),
        n_test=len(D.ids["test"]),
        archive_sha256=D.m["sha256"],
    )
    start = 0
    elapsed = 0
    history = []
    last = ck / "resume.pt"
    if last.exists():
        x = t.load(last, map_location="cpu", weights_only=False)
        assert (dict(budget=0) | x["config"]) == vars(a)
        M.restore(x["state"])
        start, elapsed, history = x["k"], x["time"], x["history"]
        random.setstate(x["rng"])
        t.set_rng_state(x["cpu"])
        t.cuda.set_rng_state(x["cuda"])
        del x
    t.cuda.reset_peak_memory_stats()
    tm = sync()
    for k in range(start + 1, a.steps + 1):
        if a.budget and elapsed >= a.budget:
            break
        i = random.choice(D.ids["train"])
        if k == 1:
            before = [v.detach().clone() for v in M.params()]
        loss = M.train(i, k)
        if k == 1:
            assert any(not t.equal(v, w) for v, w in zip(before, M.params()))
            del before
            rec["update_verified"] = True
        if not t.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        stop = a.budget and elapsed + sync() - tm >= a.budget
        if stop or k % 50 == 0 or k in [1, a.steps]:
            history.append(
                dict(
                    step=k,
                    seconds=sync() - tm + elapsed,
                    loss=float(loss),
                    gpu_mb=t.cuda.max_memory_allocated() / 2**20,
                    free_ram_mb=psutil.virtual_memory().available / 2**20,
                    free_disk_gb=shutil.disk_usage(".").free / 2**30,
                )
            )
        if (
            stop
            or k in [100, 300, 1000, 3000, 6000, 12000, 25000, a.steps]
            or k % 2000 == 0
        ):
            elapsed += sync() - tm
            with t.no_grad():
                if D.ids["val"]:
                    j = D.ids["val"][0]
                    y = M.render(D.C[j])[0]
                    history[-1]["val_psnr"] = float(
                        -10 * t.log10((y - D.image(j, "val")[0]).square().mean())
                    )
                    Image.fromarray(
                        (y.cpu().numpy() * 255).round().astype("uint8")
                    ).save(ck / f"val{k}.png")
            state = M.state()
            save_weights = stop or k == a.steps or not (
                getattr(a, "random_bg", False) or hasattr(a, "row_bias")
            )
            if save_weights:
                t.save(state[0], ck / f"{k}.pt")
            t.save(
                dict(
                    k=k,
                    state=state,
                    history=history,
                    time=elapsed,
                    rng=random.getstate(),
                    cpu=t.get_rng_state(),
                    cuda=t.cuda.get_rng_state(),
                    config=vars(a),
                ),
                ck / "next.tmp",
            )
            (ck / "next.tmp").replace(last)
            rec.update(
                step=k,
                seconds=elapsed,
                history=history,
                peak_mb=max(x["gpu_mb"] for x in history),
                parameters=sum(v.numel() for v in M.params() if v.requires_grad),
                model_bytes=(ck / f"{k}.pt").stat().st_size if save_weights else None,
                checkpoint_bytes=last.stat().st_size,
            )
            write(p, rec)
            print(rec["id"], history[-1], flush=True)
            tm = sync()
    if a.steps > 300:
        rec["status"] = "evaluating"
        write(p, rec)
        from score import evaluate

        evaluate(D, M, rec)
    rec["status"] = "done"
    write(p, rec)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument(
        "method",
        choices=[
            "hash",
            "graph",
            "kp",
            "tri",
            "rip",
            "rbf",
            "classic",
            "ku",
            "tu",
            "ru",
            "nu",
        ],
    )
    pa.add_argument("split")
    pa.add_argument("--random-bg", action="store_true")
    pa.add_argument(
        "--row-bias", type=float, default=0.0,
        help="Vertical RGB weighting on restricted splits. Try 0.5 or -0.5 for the reverse control.",
    )
    for key, val in [
        ("width", 128),
        ("steps", 3000),
        ("seed", 206),
        ("batch", 512),
        ("chunk", 4096),
        ("budget", 0),
    ]:
        pa.add_argument("--" + key, type=int, default=val)
    a = pa.parse_args()
    elevation_loss.validate(a, pa)
    repo = dict(
        ku="k-planes",
        tu="Tri-MipRF",
        ru="Rip-NeRF",
        nu="NeuRBF",
        hash="BJX",
        classic="BJX",
        graph="gaussian-splatting",
        kp="k-planes",
        rbf="NeuRBF",
        tri="Tri-MipRF",
        rip="Rip-NeRF",
    )[a.method]
    id = f"{a.split}-{a.method}-{a.width}-{a.steps}-{a.seed}-{a.batch}"
    if a.budget:
        id += f"-{a.budget}s"
    id, metrics_dir = background.configure(a, id)
    id, metrics_dir = elevation_loss.output(a, id, metrics_dir)
    p = metrics_dir / (id + ".json")
    rec = json.loads(p.read_text()) if p.exists() else {}
    if rec.get("status") == "done":
        sys.exit()
    cmd = "environments/core/Scripts/python.exe " + " ".join(sys.argv)
    rec.update(
        id=id,
        config=vars(a),
        repository=repo,
        commit=subprocess.check_output(
            ["git", "-C", "repos/" + repo, "rev-parse", "HEAD"], text=True
        ).strip(),
        hardware=t.cuda.get_device_name(),
        torch=str(t.__version__),
        command=cmd,
        evaluation=cmd + " (automatic after fit)",
        checkpoint="checkpoints/" + id,
        status="running",
        failure=None,
    )
    write(p, rec)
    try:
        run(a, rec, p)
    except Exception:
        rec.update(status="failed", failure=traceback.format_exc())
        write(p, rec)
        raise
