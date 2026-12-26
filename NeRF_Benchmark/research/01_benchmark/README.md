# 01 • Benchmark and camera checks

[Methods and deviations](../../docs/methods.md) · [Local runs](../../results/all_runs.csv) · [Initial findings](../../docs/findings.md) · [Data preparation](../../scripts/prepare.py) · Projection check (`experiments/random_bg/checkerboard.png`) · Background pairs (`experiments/random_bg/comparisons/pilot.csv`)

We compared classical NeRF, the teammate’s PyTorch hash grid, official CUDA Instant-NGP, Graphdeco Gaussian Splatting, K-Planes, Tri-MipRF, NeuRBF and Rip-NeRF. The campaign includes 111 recorded benchmark rows and 93 paired background pilots. Some rows are extra implementation variants. Keep the original method labels and reduced configurations separate. Standard Blender tests, elevation splits and real turntable tests answer different questions.

The Chair pilot exposed a failure of image-only ranking. Gaussian Splatting scored 33.20 dB while its silhouette overlap was 0.268. A new random training background per batch raised overlap to 0.980 on the same 200 test views. This is evidence about masks. It cannot verify the hidden 3D surface.

## Presentation material

Opening (`experiments/presentation/01_slides/00_opening.png`)

Benchmark (`experiments/presentation/01_slides/01_benchmark.png`)

Chair Views (`experiments/presentation/01_slides/02_chair_views.png`) · Animation (`experiments/presentation/02_motion/02_chair_views.gif`)

## Implementation

[run.py](../../scripts/run.py) · [prepare.py](../../scripts/prepare.py) · [score.py](../../scripts/score.py) · [random_bg.py](../../scripts/random_bg.py) · [check_projection.py](../../scripts/check_projection.py)

[All phases](../README.md)
