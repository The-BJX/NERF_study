# Initial observations and open questions

This is exploratory evidence at 128 pixels wide, single seed, reduced settings. Unless otherwise specified, measurements come from local 3,000-update pilots. The methods differ in sampling, initialization, optimization, parameter count and elapsed time. A difference between runs does not by itself establish a cause. See [full results](../results/all_runs.csv), [common camera rows](../results/matched.csv), [geometry diagnostics](../results/summary.csv) and [virtual diagnostics](../results/virtual_only.csv). No proposed change has been trained.

## 1. Does a good white-background rendering imply correct geometry?

### Full-image PSNR and silhouette IoU give different rankings

**Graphdeco 3DGS had the highest full-image PSNR on all five standard scenes and the lowest silhouette IoU on four.** Materials was the exception. Its 3DGS IoU reached 0.940, close to the best score of 0.970. On Chair, the same two implementations scored 0.268 and 0.947. The size of the gap varied substantially by scene.

The table reports mean held-out silhouette IoU for the 3,000-update pilots at 128 pixels wide on white backgrounds. IoU measures overlap between the predicted foreground (opacity above 0.5) and the reference mask, divided by their union. Higher is better. Bold marks the best result among the primary implementations shown.

| Method | Lego | Chair | Materials | Pos3b | Newcap |
|---|---:|---:|---:|---:|---:|
| Classical NeRF | — | 0.795 | 0.944 | — | 0.808 |
| PyTorch Instant-NGP | 0.906 | 0.693 | 0.930 | — | 0.731 |
| Graphdeco 3DGS | 0.381 | 0.268 | 0.940 | 0.309 | 0.508 |
| Official Instant-NGP | 0.429 | **0.947** | **0.970** | **0.955** | 0.714 |
| K-Planes† | 0.735 | 0.788 | 0.956 | 0.859 | 0.665 |
| Tri-MipRF† | **0.924** | 0.911 | 0.960 | 0.835 | 0.776 |
| NeuRBF† | 0.770 | 0.871 | 0.963 | 0.939 | 0.608 |
| Rip-NeRF† | 0.909 | 0.913 | 0.967 | 0.938 | **0.923** |

† Upstream field with adapted training. A dash means the local pilot was omitted. Graphdeco uses the upstream model and rasterizer with a custom training loop. See the [protocol](methods.md) and [silhouette and leakage measurements](../results/summary.csv).

**Reporting implication.** Report foreground PSNR, silhouette IoU and background opacity alongside full-image PSNR. IoU measures projected outlines. These single-seed runs cannot establish surface accuracy or explain why the gap varies by scene.

On the 200 Lego views, Graphdeco's model resolves the studs and front grille better than the short BJX hash fit. LPIPS is 0.050 vs 0.251. Yet mean opacity outside the target is 0.670 vs 0.051 and silhouette IoU is 0.381 vs 0.906. On 40 real mixed-elevation views, Graphdeco reaches 32.58 dB and LPIPS 0.015 while predicting 0.402 mean opacity on background. The hair and checkerboard look sharp but white splats extend beyond the board. Examine [Lego](../results/figures/lego-comparison.png) and the newcap rows in the [results table](../results/COMPARISON.md).

A plausible mechanism is compositing ambiguity. With C = αF + (1−α)B, the derivative of C with respect to opacity is F−B. For nearly white primitives on a white background the RGB loss supplies little opacity information. Random initialization across the box, short pruning schedules and inaccurate boundary masks are alternatives. High opacity is evidence of unwanted coverage, not a count of floating objects. Neither model has a measured 3D surface here. The original [3DGS](https://arxiv.org/abs/2308.04079) initialization and the geometric work in [2DGS](https://arxiv.org/abs/2403.17888) motivate separate checks.

**Possible direction.** First vary only initialization, comparing random points with a training-mask hull. Then cross it with a common opacity penalty including a zero-weight baseline. Fix point count, budgets and seeds. Compare RGB, IoU, leakage and foreground accuracy on identical cameras. Use a reserved validation subset for parameter choices.

## 2. What causes the loss of detail at unseen elevations?

[Compare measurements on shared cameras](../results/matched.csv).

For BJX hash, testing the exact same 31 high Lego cameras gives 21.69 dB after standard training and 18.17 dB after low-only training. Foreground PSNR drops from 17.95 to 15.22 dB. The 20 shared high newcap photographs show 19.81 vs 15.57 dB and foreground PSNR 15.59 vs 10.82 dB. In that real comparison, silhouette IoU increases slightly, from 0.712 to 0.727. A plausible silhouette can hide large color errors on the figure and board.

Narrow sets of rays leave many density and color distributions with similar image integrals. They also leave some surfaces unobserved. Fewer images, lighting, background edges and residual pose alignment between the two cameras could each contribute. The synthetic result reduces concern that real calibration is the sole cause. [RapNeRF](https://arxiv.org/abs/2205.05922) studies view extrapolation and [RegNeRF](https://arxiv.org/abs/2112.00724) examines sparse-view reconstruction.

**Possible direction.** Match training counts and azimuth bins using only official training images. Compare 37 low Lego views to 37 mixed elevations, then vary the number of high views at fixed count. Reserve the same 31 high test views. For newcap, draw both groups exclusively from the mixed training IDs and evaluate on its shared high photos. Check reprojection of board corners before attributing residuals to architecture.

## 3. Can a consistency proxy reward a blurry reconstruction?

[Inspect the virtual camera proxies](../results/virtual_only.csv).

Across 35 adjacent pairs at each elevation on newcap, BJX hash cross-view RGB error falls from 0.0536 at 10° to 0.0386 at 60°. But valid correspondence coverage falls from 90.0% to 55.0%, and the 60° image is a dark diffuse mass. Graphdeco's error rises from 0.0297 to 0.0485 as coverage goes from 86.2% to 80.7%. There are no ground-truth scores at these angles. As a separate sanity check, cross-view errors in the standard table use the nearest held-out camera. Their spacings differ from the 10° orbit increments.

The error estimator averages only on pairs with consistent predicted Z. Losing difficult pixels changes the denominator and smooth features produce small differences. Real occlusion, the depth statistic used by each renderer, and nearest-pixel sampling are other explanations. [Mip-NeRF 360](https://arxiv.org/abs/2111.12077) motivates inspecting the distribution of density along each ray.

**Possible direction.** Calibrate proxy reliability on Blender validation images with known RGB. Cross the visibility threshold with the camera separation, compare median and expected depth, report retained support and edge detail, and test whether each proxy ranks checkpoints in the same order as foreground fidelity. Keep a separate untouched final test split. Do not infer high-angle real quality solely from this proxy.

## Follow-up evidence from upstream implementations

### Detail and geometry over time

[Long-run panels](../results/figures/lego-long-comparison.png) and [checkpoint curves](../results/figures/validation-geometry.png) use different evaluation pools. The former cover a single common test camera. The latter use ten fixed official validation images, following each run over time without selecting a checkpoint.

Graphdeco at 30k updates has the strongest final Lego RGB result among these schedules (33.06 dB, LPIPS 0.013). Its high score does not establish a superior surface. On the same ten validation cameras, the upstream Tri-MipRF field goes from 24.38 to 26.16 dB between 3k and 12k, but IoU falls from 0.897 to 0.762 and mean leakage rises from 0.073 to 0.161. The upstream Rip-NeRF field goes from 24.98 to 28.80 dB between 3k and 25k with IoU falling from 0.792 to 0.755. These are changes within the longer runs. Graphdeco's 3k checkpoint in the 30k run coincides with an opacity reset. Do not interpret that temporary drop as an independent short-run baseline.

### Camera coverage and representation

The locally generated Lego panel (`results/figures/high-evidence.png`) shows a failure case where NVlabs renders just the lower portion of the vehicle. Across the 31 high test cameras, the standard fit scores 27.14 dB and the low-only fit scores 10.95 dB. The corresponding Graphdeco pair scores 29.30 and 20.80 dB. Rip-NeRF's adapted field scores 24.26 and 21.51 dB. For the low-only NVlabs run the first low validation camera also drops from 25.65 at 1k to 18.17 dB at 3k. This suggests training instability or excessive opacity may contribute alongside missing views. The low-only NVlabs run has 0.983 mean background opacity. Repeat over several seeds, check occupancy and accumulated opacity before and after the loss of validation quality, and inspect calibration under the same camera transform before making a representation-level claim.

### Real capture

Pos3b has only one elevation band. On 20 actual held-out photos Graphdeco has 32.72 dB and 0.309 IoU, while official NVlabs has 28.83 dB and 0.955 IoU. At 60° Graphdeco's opacity exceeds 0.5 on 99.2% of the image averaged over the recorded virtual pairs. Such extensive support weakens the interpretation of a small reprojection error. Compare the [virtual orbit diagnostics](../results/virtual_only.csv) with the [held-out measurements](../results/summary.csv). No virtual PSNR is available. Models were trained at reduced resolution, making thin details, aliasing and silhouette thresholds additional confounders. Camera calibration is checked against provided geometry, not independently surveyed.

## Additional cross-scene check

Across the short Chair fits Graphdeco records PSNR 33.20 dB and IoU 0.268 while NVlabs records 31.46 dB and 0.947. On Materials the same two implementations record 26.41 dB and 0.940 versus 24.60 dB and 0.970. The RGB–opacity discrepancy is therefore strongly scene-dependent. Compare [Chair](../results/figures/chair-comparison.png) with [Materials](../results/figures/materials-comparison.png) before inferring a general property of splatting. Differences in visible background, color and camera coverage are plausible confounders. A follow-up can randomize initialization seeds and separately change only the training background under identical cameras.
