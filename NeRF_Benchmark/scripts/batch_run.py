"""Sequential queue. Launch from the benchmark root."""

import sys
import subprocess
import json
import time
import shutil
import msvcrt
from pathlib import Path as P

P("experiments").mkdir(exist_ok=True)
lock = open("experiments/queue.lock", "a+")
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
methods = "graph kp tri rbf rip classic".split()


def run(m, s, steps):
    if shutil.disk_usage(".").free < 7 * 2**30:
        raise RuntimeError("disk guard")
    for batch, chunk in [(512, 4096), (256, 4096), (256, 1024)]:
        tag = f"{s}-{m}-128-{steps}-206-{batch}"
        path = P("results/metrics", tag + ".json")
        if path.exists() and json.loads(path.read_text())["status"] == "done":
            return True
        with open("experiments/" + tag + ".log", "a") as f:
            print(time.ctime(), tag, flush=True)
            code = subprocess.call(
                [
                    sys.executable,
                    "scripts/run.py",
                    m,
                    s,
                    "--steps",
                    str(steps),
                    "--batch",
                    str(batch),
                    "--chunk",
                    str(chunk),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if code == 0:
            return True
        if (
            not path.exists()
            or "out of memory"
            not in str(json.loads(path.read_text()).get("failure")).lower()
        ):
            break
    return False


if __name__ == "__main__":
    active = ["hash"]
    for m in methods:
        if run(m, "lego_high" if m == "classic" else "lego", 100):
            active.append(m)
    for s in [
        "lego",
        "newcap",
        "lego_high",
        "newcap_v1",
        "pos3b",
        "chair",
        "materials",
        "newcap_v2",
    ]:
        for m in active:
            if (s == "lego" and m == "classic") or (
                s == "pos3b" and m in ["classic", "hash"]
            ):
                continue
            run(m, s, 3000)
        if P("scripts/report.py").exists():
            subprocess.call([sys.executable, "scripts/report.py"])
