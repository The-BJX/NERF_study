"""Read existing records only. Compare weighted fits against the matching baseline."""

import csv
import json
from pathlib import Path


ROOT = Path("experiments/row_bias")
METRICS = ("psnr", "fg_psnr", "ssim", "lpips", "iou", "leak")


def pair(record):
    config = record["config"].copy()
    strength = config.pop("row_bias")
    baseline_id, suffix = record["id"].rsplit("-row-v1-", 1)
    if float(suffix) != strength:
        raise ValueError("Run ID and strength disagree")
    random_bg = config.get("random_bg", False)
    directory = Path("experiments/random_bg/metrics" if random_bg else "results/metrics")
    base = json.loads((directory / f"{baseline_id}.json").read_text())
    if base["status"] != "done" or base["id"] != baseline_id:
        raise ValueError(f"Invalid baseline {baseline_id}")
    if ({"budget": 0} | base["config"]) != ({"budget": 0} | config):
        raise ValueError(f"Configuration mismatch for {baseline_id}")
    for key in ("commit", "archive_sha256", "resolution", "step"):
        if record[key] != base[key]:
            raise ValueError(f"{key} mismatch for {baseline_id}")
    ids = [v["id"] for v in record["views"]]
    if not ids or ids != [v["id"] for v in base["views"]]:
        raise ValueError(f"Held-out views differ for {baseline_id}")
    row = dict(
        baseline=baseline_id, variant=record["id"], split=config["split"],
        method=config["method"], random_bg=random_bg, row_bias=strength, views=len(ids),
    )
    for metric in METRICS:
        before, after = base["metrics"][metric], record["metrics"][metric]
        row["baseline_" + metric] = before
        row["weighted_" + metric] = after
        row["delta_" + metric] = after - before
    return row


def main():
    rows = []
    for path in sorted((ROOT / "metrics").glob("*.json")):
        record = json.loads(path.read_text())
        if record["status"] == "done" and record.get("views"):
            rows.append(pair(record))
    if not rows:
        raise SystemExit("No completed row-weighted test sweeps found")
    with (ROOT / "paired.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
