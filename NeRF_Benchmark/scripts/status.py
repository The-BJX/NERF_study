"""Refresh the human and machine readable indexes, without importing GPU libraries."""

import csv
import json
import time
import statistics
import shutil
from pathlib import Path as P


def collect():
    P("experiments").mkdir(exist_ok=True)
    P("results").mkdir(exist_ok=True)
    records = [
        json.loads(p.read_text()) for p in sorted(P("results/metrics").glob("*.json"))
    ]
    reg = [
        {k: v for k, v in r.items() if k not in ["views", "history"]} for r in records
    ]
    P("experiments/registry.json").write_text(json.dumps(reg, indent=1))
    rows = []
    smoke = []
    issues = []
    movies = []
    for r in records:
        if r["status"] != "done":
            issues.append(
                r["id"]
                + " — "
                + ((r.get("failure") or r["status"]).strip().splitlines()[-1])
            )
            continue
        if "metrics" not in r:
            smoke.append(r["id"])
            continue
        a = r["config"]
        kind = (
            "fixed time"
            if a.get("budget")
            else ("pilot" if a["steps"] == 3000 else "long")
        )
        rows.append(
            dict(
                group=kind,
                split=a["split"],
                method=a["method"],
                steps=r["step"],
                test=len(r["views"]),
                **r["metrics"],
                seconds=r["seconds"],
                torch_MiB=r.get("peak_mb"),
                device_MiB=r.get("device_used_peak_mb"),
                params=r["parameters"],
                model_MB=r["model_bytes"] / 1e6,
                resume_MB=r["checkpoint_bytes"] / 1e6,
                run_id=r["id"],
            )
        )
    for p in P("results/videos").glob("*/proxy.json"):
        values = json.loads(p.read_text())
        for e in sorted(set(x["elevation"] for x in values)):
            subset = [x for x in values if x["elevation"] == e]
            avg = lambda k: (
                statistics.mean(x[k] for x in subset if x[k] != None)
                if any(x[k] != None for x in subset)
                else None
            )
            movies.append(
                dict(
                    id=p.parent.name,
                    elevation=e,
                    cross_mae=avg("mae"),
                    coverage=avg("coverage"),
                    area=avg("silhouette_area"),
                )
            )
    for name, data in [("all_runs", rows), ("virtual_only", movies)]:
        if data:
            with open(f"results/{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    summary = [
        "# Local measurements",
        "",
        "Graphdeco 3DGS uses graph. Official NVlabs Instant-NGP uses nv. BJX PyTorch hash and classical NeRF use hash and classic.",
        "",
        "Upstream field classes with adapted trainers use ku (K-Planes), tu (Tri-MipRF), nu (NeuRBF) and ru (Rip-NeRF). Separate representation studies use kp, tri, rbf and rip. See [implementation differences](../docs/methods.md).",
        "",
        "newcap_v1 trains low and tests high. newcap_v2 reverses the cameras. lego_high trains at ≤25° and tests at ≥45°. Standard and restricted runs have different training counts. See [paired cameras](matched.csv).",
        "",
        "PSNR and foreground PSNR are in dB. Higher is better for PSNR, SSIM and IoU. Lower is better for LPIPS and background leakage. Compare timing with care because the Graphdeco adapter renders opacity separately and the NVlabs binding returns CPU arrays.",
        "",
        "",
        "At width 128. All pilot rows use 3,000 updates. Wall times differ. See [protocol](../docs/methods.md) before interpreting. Metrics are means over test images. A dash indicates unavailable measurements.",
        "",
    ]
    for group in ["pilot", "fixed time", "long"]:
        subset = [r for r in rows if r["group"] == group]
        if not subset:
            continue
        summary += [
            "## " + group.title(),
            "",
            "| Split | Model | Steps | Views | PSNR | FG PSNR | SSIM | LPIPS | IoU | Leak | Fit s | FPS |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in subset:
            summary.append(
                "| {split} | {method} | {steps} | {test} | {psnr:.2f} | {fg_psnr:.2f} | {ssim:.3f} | {lpips:.3f} | {iou:.3f} | {leak:.3f} | {seconds:.1f} | {fps:.1f} |".format(
                    **r
                )
            )
        summary += [""]
    P("results/COMPARISON.md").write_text("\n".join(summary), encoding="utf8")
    status = [
        "# AI206 checkpoint",
        time.ctime(),
        f"{len(smoke)} smoke checks and {len(rows)} full test sweeps completed. {shutil.disk_usage('.').free / 2**30:.1f} GiB free on the workspace disk.",
        "",
        "See [comparison](results/COMPARISON.md), [experiment log](EXPERIMENT_LOG.md), [data checks](docs/audit.log) and [protocol](docs/methods.md). The per-run JSON files are authoritative.",
        "",
        "## Running, interrupted or failed",
        "",
        *["- " + x for x in issues],
        "",
        "## Completed smoke checks",
        "",
        *["- " + x for x in smoke],
        "",
        "## Resume",
        "",
        "Use Windows PowerShell in NeRF_Benchmark. Inspect experiments/queue.log and the last line of the job log before launching anything. python below means environments/core/Scripts/python.exe.",
        "",
        "1. python scripts/batch_run.py resumes the reduced matrix. The file lock prevents a second batch.",
        "2. python scripts/stages.py fields time long movies resumes additional runs. Ensure the extension builds finished first.",
        "3. python scripts/report.py then python scripts/audit.py and python scripts/status.py refresh figures and tables.",
        "4. Keep the original captures private. No pushes. Hold all research changes until a direction has been selected.",
    ]
    P("PROGRESS.md").write_text("\n".join(status), encoding="utf8")
    print(status[2], *issues, sep="\n")


if __name__ == "__main__":
    collect()
