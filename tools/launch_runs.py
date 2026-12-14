#!/usr/bin/env python
"""Launch the three training runs on the server, detached (setsid).

    python tools/launch_runs.py [--only ngp,3dgs] [--quick]

Each run writes ``runs/<name>/train.log``, ``runs/<name>/EXIT`` (exit code) and
``runs/<name>/DONE`` (marker used by the poller).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("NERF_PY", "/root/miniconda3/bin/python")

COMMON = ["--data", "data/sword"]


def specs(quick: bool):
    if quick:
        return {
            "ngp": ["-m", "instant_ngp.train", *COMMON, "--out", "runs/ngp",
                    "--iters", "3000", "--eval-every", "1500", "--save-every", "3000"],
            "3dgs": ["-m", "gaussian_splatting.train", *COMMON, "--out", "runs/3dgs",
                     "--iters", "3000", "--eval-every", "1500", "--save-every", "3000"],
            "nerf": ["-m", "nerf_classic.train", *COMMON, "--out", "runs/nerf",
                     "--iters", "3000", "--eval-every", "1500", "--save-every", "3000"],
        }
    return {
        # pure-PyTorch hash grid, 512px, ~20 min alone on a 4090
        "ngp": ["-m", "instant_ngp.train", *COMMON, "--out", "runs/ngp",
                "--iters", "25000", "--eval-every", "5000", "--save-every", "10000"],
        # pure-PyTorch tile rasteriser, 512px, ~60-90 min alone
        "3dgs": ["-m", "gaussian_splatting.train", *COMMON, "--out", "runs/3dgs",
                 "--iters", "25000", "--max-gaussians", "150000",
                 "--eval-every", "5000", "--save-every", "10000"],
        # 8x256 MLP, 64+128 samples, 512px, ~50-70 min alone
        "nerf": ["-m", "nerf_classic.train", *COMMON, "--out", "runs/nerf",
                 "--iters", "30000", "--eval-every", "10000", "--save-every", "15000"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="ngp,3dgs,nerf")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    wanted = [s.strip() for s in args.only.split(",") if s.strip()]
    for name, args_ in specs(args.quick).items():
        if name not in wanted:
            continue
        out = os.path.join("runs", name)
        os.makedirs(out, exist_ok=True)
        for marker in ("DONE", "EXIT"):
            try:
                os.remove(os.path.join(out, marker))
            except FileNotFoundError:
                pass
        log_path = os.path.join(out, "train.log")
        with open(log_path, "w") as log:
            p = subprocess.Popen([PY, "-u", *args_], stdout=log, stderr=subprocess.STDOUT,
                                 cwd=ROOT, start_new_session=True)
        with open(os.path.join(out, "PID"), "w") as fh:
            fh.write(str(p.pid))
        print(f"[launch] {name}: pid {p.pid} -> {log_path}")

    # a tiny supervisor that writes the DONE markers once the pids exit
    script = os.path.join(ROOT, "runs", "_supervise.sh")
    with open(script, "w") as fh:
        fh.write("#!/usr/bin/env bash\ncd %s\n" % ROOT)
        for name in wanted:
            fh.write(
                f"while kill -0 $(cat runs/{name}/PID) 2>/dev/null; do sleep 5; done\n"
                f"wait_pid=$(cat runs/{name}/PID); "
                f"( tail -n 200 runs/{name}/train.log | grep -q Traceback ) "
                f"&& echo 1 > runs/{name}/EXIT || echo 0 > runs/{name}/EXIT\n"
                f"touch runs/{name}/DONE\n")
        fh.write("touch runs/ALL_DONE\n")
    subprocess.Popen(["bash", script], cwd=ROOT, start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("[launch] supervisor started")


if __name__ == "__main__":
    sys.exit(main())
