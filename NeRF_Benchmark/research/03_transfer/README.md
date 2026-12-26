# 03 • Transfer, adaptation and forgetting

[Transfer definitions](../../scripts/transfer/README.md) · [Shared decoder and combinations](../../docs/measurements/transfer/BC.csv) · [Residual updates](../../docs/measurements/track_d/summary.csv) · [Continual learning](../../docs/measurements/track_e/1000/summary.csv) · Retention (`experiments/track_e/1000/retention.csv`)

Tracks B and C separated a fresh spatial grid from a reusable network that predicts density and color. Chair + Materials supplied the frozen reference decoder (P2). Newcap V1 reached 15.63 dB foreground at 3,000 steps. The combined prior, empty-space and direction experiment (C4) reached 15.99 dB on this split. It changed multiple factors.

Track D explored small residual changes and controls over 195 recorded fits. R7 gained 0.136 dB foreground in the 12,000-step summary, with no reliable advantage across all conditions. Track E tested sequential learning in 45 runs. Replaying old decoder inputs reduced mean loss on prior objects from 2.629 to 0.182 dB. Validation-gated inheritance gave 0.226 dB. Retention and forward transfer are different outcomes. Related captures should not be counted as independent identities.

## Presentation material

Grid Learning (`experiments/presentation/01_slides/04_grid_learning.png`) · Animation (`experiments/presentation/02_motion/04_grid_learning.gif`)

Retention (`experiments/presentation/01_slides/14_retention.png`)

## Implementation

[run_bc.py](../../scripts/run_bc.py) · [run_d.py](../../scripts/run_d.py) · [continual.py](../../scripts/continual.py) · [transfer/learning.py](../../scripts/transfer/learning.py)

[All phases](../README.md)
