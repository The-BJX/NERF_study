# AI206 • Research map

Play the offline presentation (`experiments/presentation/Present.html`) · PDF (`experiments/presentation/AI206.pdf`) · All animations (`experiments/presentation/02_motion/`) · Slide images (`experiments/presentation/01_slides/`) · Evidence tables (`experiments/presentation/03_evidence/`) · `experiments/presentation/Notes.md`

**Central question.** What must a neural renderer learn to reconstruct an object from an unfamiliar angle, and how much can a new object reuse?

The six phases below organize the project by question. The lettered experiment names remain stable so old commands and saved references still work. Start with the local presentation above. Experimental artifacts are local and may be absent from a clean Git checkout.

## 01 • Benchmark and camera checks

[Methods and deviations](docs/methods.md) · [Local runs](results/all_runs.csv) · [Initial findings](docs/findings.md) · [Data preparation](scripts/prepare.py) · Projection check (`experiments/random_bg/checkerboard.png`) · Background pairs (`experiments/random_bg/comparisons/pilot.csv`)

We compared classical NeRF, the teammate’s PyTorch hash grid, official CUDA Instant-NGP, Graphdeco Gaussian Splatting, K-Planes, Tri-MipRF, NeuRBF and Rip-NeRF. The campaign includes 111 recorded benchmark rows and 93 paired background pilots. Some rows are extra implementation variants. Keep the original method labels and reduced configurations separate. Standard Blender tests, elevation splits and real turntable tests answer different questions.

The Chair pilot exposed a failure of image-only ranking. Gaussian Splatting scored 33.20 dB while its silhouette overlap was 0.268. A new random training background per batch raised overlap to 0.980 on the same 200 test views. This is evidence about masks. It cannot verify the hidden 3D surface.

## 02 • Unfamiliar elevations and occlusion

Pixel weights (`experiments/row_bias/paired.csv`) · Color and density separation (`experiments/color_extrapolation/phase2/summary.csv`) · [Direction intervention](experiments/color_extrapolation/overnight/README.md) · [Occlusion diagnostic](experiments/color_extrapolation/occlusion_phase1/README.md) · [Occlusion treatments](experiments/color_extrapolation/occlusion_phase2/README.md) · [Density penalties](docs/measurements/transfer/trackA.csv)

The 63 pixel-weight comparisons did not establish a reliable improvement. A separate color-direction study compared constant, azimuthal, angular, spatial and independent variants. Perturbing only the color direction by up to 15 degrees increased foreground PSNR by 3.18 and 3.98 dB on opposite Newcap elevation shifts at 3,000 updates. Mixed views and standard Lego did not show the same gains. The two real splits share an object.

A front surface can suppress gradients to points behind it. Yet severe occlusion from every training camera accounted for little sampled error. Across 54 follow-up fits, temporarily changing visibility or sampling supplied no consistent geometric benefit. Track A tested empty-space and hidden-density penalties. Hidden attenuation on Newcap V1 at 3,000 steps scored 13.84 dB foreground versus 14.79 for the matching direction-perturbed baseline. A lack of visibility is weak evidence for empty space.

## 03 • Transfer, adaptation and forgetting

[Transfer definitions](scripts/transfer/README.md) · [Shared decoder and combinations](docs/measurements/transfer/BC.csv) · [Residual updates](docs/measurements/track_d/summary.csv) · [Continual learning](docs/measurements/track_e/1000/summary.csv) · Retention (`experiments/track_e/1000/retention.csv`)

Tracks B and C separated a fresh spatial grid from a reusable network that predicts density and color. Chair + Materials supplied the frozen reference decoder (P2). Newcap V1 reached 15.63 dB foreground at 3,000 steps. The combined prior, empty-space and direction experiment (C4) reached 15.99 dB on this split. It changed multiple factors.

Track D explored small residual changes and controls over 195 recorded fits. R7 gained 0.136 dB foreground in the 12,000-step summary, with no reliable advantage across all conditions. Track E tested sequential learning in 45 runs. Replaying old decoder inputs reduced mean loss on prior objects from 2.629 to 0.182 dB. Validation-gated inheritance gave 0.226 dB. Retention and forward transfer are different outcomes. Related captures should not be counted as independent identities.

## 04 • Two designed pretraining objects

[Object definitions](scripts/f_objects.py) · 1,000-step pilot (`experiments/track_f/summary.csv`) · [Three-seed experiment](docs/measurements/track_f2/summary.csv) · Gradient probe (`experiments/track_f2/probe.csv`)

Track F shared a decoder across independently learned grids for a mechanical assembly and a textured, reflective object. A pilot included scratch and frozen-random controls. The second stage ran eight variants on three targets and three adaptation seeds. The designed pair averaged 18.98 dB foreground versus 18.70 for Chair + Materials, 18.78 for Drums + Ficus and 17.63 for scratch. It lost 0.18 dB to Chair + Materials on the real elevation test. The geometry-rich source alone transferred poorly despite successful source fitting. This was image supervision on a particular object. It did not isolate geometry from material.

## 05 • Direct density supervision and internal structure

[Direct fields](docs/measurements/track_g1/comparison.csv) · Density atlas (`experiments/density/Density.pdf`) · Volume statistics (`experiments/density/metrics.csv`) · Ray profiles (`experiments/density/rays.csv`)

Track G tested solid, hollow, hybrid and occupancy targets plus a short rendering calibration. Direct optimization took about 26 seconds. The four direct-only decoders produced opaque backgrounds during ordinary adaptation. Hybrid pretraining followed by 300 rendering updates took 34 seconds in total and largely restored transfer.

The density investigation queried 32 existing fields at 256 cubed resolution. The successful image-trained pair had a median normalized density of 33.25 inside the smooth object. After calibrated direct training the median was below 0.001. Learned density measures extinction. The object interior is underconstrained by external photographs. Slice animations move through fixed fields.

## 06 • Rendering domain, initialization and loss

Original and reset tests (`experiments/g_audit/tests.csv`) · Cube restriction (`experiments/g_audit/clipped.csv`) · Spatial decomposition (`experiments/g_audit/support.csv`) · [Final comparison](docs/measurements/track_g2/comparison.csv) · Paired changes (`experiments/track_g2/effects.csv`)

The renderer sampled outside the cube used for direct training. Restricting the original hybrid source field improved silhouette overlap on the material object from 0.341 to 0.865. Resetting the grid exposed a second problem. Accumulated opacity saturates, so even an incorrect foreground prediction can have almost zero background gradient. Penalizing integrated density directly on confidently empty rays restored learning.

The final experiment crossed cube restriction (D), a fresh-grid density penalty (I) and background optical thickness (T) on the hybrid decoder (G3). G5 adds rendering calibration. F6 is the image-trained designed pair. A T suffix adds the thickness loss. Initialization helped early recovery. The combined configuration averaged 18.86 dB versus 19.59 for thickness alone. Image training with thickness reached 21.00 dB, calibrated training with thickness 20.52. Calibrated training used less recorded pretraining time but still had worse perceptual error.

## How to interpret the evidence

All scores are local reduced-resolution measurements. PSNR is a logarithmic pixel-accuracy metric in decibels. Foreground PSNR restricts the error to reference foreground pixels. Silhouette overlap is intersection over union at opacity 0.5. Perceptual error is VGG-based LPIPS, lower is better. Background opacity on strictly zero-mask pixels and leakage on all pixels outside a thresholded mask differ. Cross-view agreement is an indirect geometry measure. Virtual cameras lack ground truth.

The latest factorial comparison uses one seed, two targets and 3,000 adaptation steps. Only the Track F confirmation and specific direction tests use three adaptation seeds. Costs come from separate desktop sessions with different grid handling. The 10–20 object replacement claim, generalization to more physical identities and true interior geometry remain open.

## Workspace and reproduction

- [scripts](scripts/) contains research entry points. [Presentation scripts](scripts/presentation/) access only existing artifacts.
- `datasets/` keeps original captures, processed data and splits. `repos/` and [environments](environments/) hold dependencies.
- experiments (`experiments/`) contains local runs and their histories. [results](results/) contains baseline tables and rendered views. Existing paths remain intact.
- [README](README.md), [run log](EXPERIMENT_LOG.md) and [implementation notes](docs/methods.md) describe the initial benchmark. This guide covers the later research.

From NeRF_Benchmark, rebuild the presentation with the existing core environment.

~~~powershell
& environments/core/Scripts/python.exe scripts/presentation/motion.py
& environments/core/Scripts/python.exe scripts/presentation/deck.py
& environments/core/Scripts/python.exe scripts/presentation/publish.py
~~~

The scripts reuse existing snapshots, masks and volumes. The output includes local real-object imagery. Review permissions before external distribution.
