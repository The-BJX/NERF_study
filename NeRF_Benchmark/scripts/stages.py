"""Additional serial stages for compiled upstream fields, timing and longer runs."""

import json
import subprocess
import sys
import shutil
import time
from pathlib import Path as P


def run(method, s, steps=3000, budget=0):
    for p in P("results/metrics").glob(f"{s}-{method}-128-{steps}-*.json"):
        state = json.loads(p.read_text())
        if state["config"].get("budget", 0) == budget and state["status"] == "done":
            return True
    if shutil.disk_usage(".").free < 7 * 2**30:
        raise RuntimeError("Disk guard")
    cmd = [sys.executable, "scripts/run.py", method, s, "--steps", str(steps)]
    if method in ["nu", "ru"]:
        cmd += ["--batch", "256", "--chunk", "1024"]
    if method == "nv":
        cmd = [sys.executable, "scripts/nv.py", s, str(steps)]
    if budget:
        cmd += ["--budget", str(budget)]
    log = P("experiments", f"{s}_{method}_{steps}_{budget}.log")
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as f:
        print(time.ctime(), log, flush=True)
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT) == 0


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        if stage == "fields":
            models = [m for m in ["ku", "tu", "nu", "ru", "nv"] if run(m, "lego", 100)]
            for s in [
                "lego",
                "newcap",
                "pos3b",
                "lego_high",
                "newcap_v1",
                "chair",
                "materials",
                "newcap_v2",
            ]:
                for m in models:
                    run(m, s)
        elif stage == "time":
            for m in [
                "graph",
                "hash",
                "kp",
                "tri",
                "rbf",
                "rip",
                "ku",
                "tu",
                "nu",
                "ru",
                "nv",
            ]:
                run(m, "lego", 30000, 20)
        elif stage == "long":
            for m, k in [
                ("graph", 30000),
                ("hash", 12000),
                ("ku", 12000),
                ("tu", 12000),
                ("nu", 12000),
                ("ru", 25000),
                ("nv", 12000),
            ]:
                if any(
                    json.loads(x.read_text()).get("status") == "done"
                    for x in P("results/metrics").glob(f"lego-{m}-128-3000-*.json")
                ):
                    run(m, "lego", k)
        elif stage == "movies":
            subprocess.run(
                [
                    sys.executable,
                    "scripts/orbits.py",
                    "lego",
                    "newcap",
                    "pos3b",
                    "newcap_v1",
                    "lego_high",
                ],
                check=True,
            )
        else:
            raise ValueError(stage)
        subprocess.run([sys.executable, "scripts/report.py"], check=True)
