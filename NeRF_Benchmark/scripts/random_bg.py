"""Replay completed white-background fits sequentially and compare held-out metrics."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path("experiments/random_bg")


def command(c):
    if c["method"] == "nv":
        cmd = [sys.executable, "scripts/nv.py", c["split"], str(c["steps"])]
    else:
        cmd = [sys.executable, "scripts/run.py", c["method"], c["split"]]
        for key in ("steps", "width", "seed", "batch", "chunk"):
            cmd.extend(["--" + key, str(c[key])])
    if c.get("budget"):
        cmd.extend(["--budget", str(c["budget"])])
    return cmd + ["--random-bg"]


def paired(base, variant):
    expected = dict(budget=0) | base["config"] | {"random_bg": True}
    if variant["status"] != "done" or expected != variant["config"]:
        raise ValueError("Incomplete run or mismatched training configuration")
    for key in ("commit", "resolution", "archive_sha256"):
        if base.get(key) != variant.get(key):
            raise ValueError(f"Mismatch in {key}")
    ids = [v["id"] for v in base["views"]]
    if not ids or ids != [v["id"] for v in variant["views"]]:
        raise ValueError("Test cameras differ")
    row = dict(white_id=base["id"], random_id=variant["id"], views=len(ids))
    for key in ("iou", "leak", "psnr", "fg_psnr", "ssim", "lpips"):
        a, b = base["metrics"][key], variant["metrics"][key]
        row["white_" + key] = a
        row["random_" + key] = b
        row["delta_" + key] = b - a
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["pilot", "long", "time", "all"], default="pilot")
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--method", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    rows, failures = [], []
    for path in sorted(Path("results/metrics").glob("*.json")):
        base = json.loads(path.read_text())
        c = base["config"]
        if base["status"] != "done" or not base.get("views") or c.get("random_bg"):
            continue
        group = "time" if c.get("budget") else "pilot" if c["steps"] == 3000 else "long"
        if args.group not in ("all", group):
            continue
        if args.split and c["split"] not in args.split:
            continue
        if args.method and c["method"] not in args.method:
            continue
        target = ROOT / "metrics" / (base["id"] + "-randbg.json")
        try:
            done = target.exists() and json.loads(target.read_text())["status"] == "done"
            if not done and not args.report_only:
                if shutil.disk_usage(".").free < 7 * 2**30:
                    raise RuntimeError("Less than 7 GiB free. Stopping the queue.")
                subprocess.run(command(c), check=True)
            rows.append(paired(base, json.loads(target.read_text())))
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            failures.append(base["id"])
            print(base["id"], exc, file=sys.stderr)
    if rows:
        dest = ROOT / "comparisons"
        dest.mkdir(parents=True, exist_ok=True)
        name = "_".join([args.group, *(args.split or []), *(args.method or [])])
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if failures or not rows:
        raise SystemExit(f"{len(rows)} paired runs, {len(failures)} missing or invalid")


if __name__ == "__main__":
    main()
