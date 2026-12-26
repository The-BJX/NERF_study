# 05 • Direct density supervision and internal structure

[Direct fields](../../docs/measurements/track_g1/comparison.csv) · Density atlas (`experiments/density/Density.pdf`) · Volume statistics (`experiments/density/metrics.csv`) · Ray profiles (`experiments/density/rays.csv`)

Track G tested solid, hollow, hybrid and occupancy targets plus a short rendering calibration. Direct optimization took about 26 seconds. The four direct-only decoders produced opaque backgrounds during ordinary adaptation. Hybrid pretraining followed by 300 rendering updates took 34 seconds in total and largely restored transfer.

The density investigation queried 32 existing fields at 256 cubed resolution. The successful image-trained pair had a median normalized density of 33.25 inside the smooth object. After calibrated direct training the median was below 0.001. Learned density measures extinction. The object interior is underconstrained by external photographs. Slice animations move through fixed fields.

## Presentation material

Cost (`experiments/presentation/01_slides/07_cost.png`)

Density Sections (`experiments/presentation/01_slides/08_density_sections.png`) · Animation (`experiments/presentation/02_motion/08_density_sections.gif`)

## Implementation

[run_g.py](../../scripts/run_g.py) · [probe_g.py](../../scripts/probe_g.py) · [density_extract.py](../../scripts/density_extract.py) · [density_stats.py](../../scripts/density_stats.py) · [density_sheets.py](../../scripts/density_sheets.py) · [density_report.py](../../scripts/density_report.py)

[All phases](../README.md)
