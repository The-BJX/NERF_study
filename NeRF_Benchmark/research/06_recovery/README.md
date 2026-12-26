# 06 • Rendering domain, initialization and loss

Original and reset tests (`experiments/g_audit/tests.csv`) · Cube restriction (`experiments/g_audit/clipped.csv`) · Spatial decomposition (`experiments/g_audit/support.csv`) · [Final comparison](../../docs/measurements/track_g2/comparison.csv) · Paired changes (`experiments/track_g2/effects.csv`)

The renderer sampled outside the cube used for direct training. Restricting the original hybrid source field improved silhouette overlap on the material object from 0.341 to 0.865. Resetting the grid exposed a second problem. Accumulated opacity saturates, so even an incorrect foreground prediction can have almost zero background gradient. Penalizing integrated density directly on confidently empty rays restored learning.

The final experiment crossed cube restriction (D), a fresh-grid density penalty (I) and background optical thickness (T) on the hybrid decoder (G3). G5 adds rendering calibration. F6 is the image-trained designed pair. A T suffix adds the thickness loss. Initialization helped early recovery. The combined configuration averaged 18.86 dB versus 19.59 for thickness alone. Image training with thickness reached 21.00 dB, calibrated training with thickness 20.52. Calibrated training used less recorded pretraining time but still had worse perceptual error.

## Presentation material

Domain (`experiments/presentation/01_slides/09_domain.png`)

Loss Recovery (`experiments/presentation/01_slides/10_loss_recovery.png`) · Animation (`experiments/presentation/02_motion/10_loss_recovery.gif`)

Changes (`experiments/presentation/01_slides/11_changes.png`)

Close (`experiments/presentation/01_slides/12_close.png`)

## Implementation

[g_source.py](../../scripts/g_source.py) · [g_reset.py](../../scripts/g_reset.py) · [g_clip.py](../../scripts/g_clip.py) · [g_support.py](../../scripts/g_support.py) · [run_g2.py](../../scripts/run_g2.py) · [eval_g2.py](../../scripts/eval_g2.py) · [report_g2.py](../../scripts/report_g2.py)

[All phases](../README.md)
