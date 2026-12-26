# 02 • Unfamiliar elevations and occlusion

Pixel weights (`experiments/row_bias/paired.csv`) · Color and density separation (`experiments/color_extrapolation/phase2/summary.csv`) · [Direction intervention](../../experiments/color_extrapolation/overnight/README.md) · [Occlusion diagnostic](../../experiments/color_extrapolation/occlusion_phase1/README.md) · [Occlusion treatments](../../experiments/color_extrapolation/occlusion_phase2/README.md) · [Density penalties](../../docs/measurements/transfer/trackA.csv)

The 63 pixel-weight comparisons did not establish a reliable improvement. A separate color-direction study compared constant, azimuthal, angular, spatial and independent variants. Perturbing only the color direction by up to 15 degrees increased foreground PSNR by 3.18 and 3.98 dB on opposite Newcap elevation shifts at 3,000 updates. Mixed views and standard Lego did not show the same gains. The two real splits share an object.

A front surface can suppress gradients to points behind it. Yet severe occlusion from every training camera accounted for little sampled error. Across 54 follow-up fits, temporarily changing visibility or sampling supplied no consistent geometric benefit. Track A tested empty-space and hidden-density penalties. Hidden attenuation on Newcap V1 at 3,000 steps scored 13.84 dB foreground versus 14.79 for the matching direction-perturbed baseline. A lack of visibility is weak evidence for empty space.

## Presentation material

Direction (`experiments/presentation/01_slides/03_direction.png`)

Other Tests (`experiments/presentation/01_slides/13_other_tests.png`)

## Implementation

[compare_row_bias.py](../../scripts/compare_row_bias.py) · [elevation_loss.py](../../scripts/elevation_loss.py) · [transfer/density.py](../../scripts/transfer/density.py)

Elevation and occlusion scripts (`experiments/color_extrapolation/scripts/`)

[All phases](../README.md)
