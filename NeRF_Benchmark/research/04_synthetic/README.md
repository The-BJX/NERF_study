# 04 • Two designed pretraining objects

[Object definitions](../../scripts/f_objects.py) · 1,000-step pilot (`experiments/track_f/summary.csv`) · [Three-seed experiment](../../docs/measurements/track_f2/summary.csv) · Gradient probe (`experiments/track_f2/probe.csv`)

Track F shared a decoder across independently learned grids for a mechanical assembly and a textured, reflective object. A pilot included scratch and frozen-random controls. The second stage ran eight variants on three targets and three adaptation seeds. The designed pair averaged 18.98 dB foreground versus 18.70 for Chair + Materials, 18.78 for Drums + Ficus and 17.63 for scratch. It lost 0.18 dB to Chair + Materials on the real elevation test. The geometry-rich source alone transferred poorly despite successful source fitting. This was image supervision on a particular object. It did not isolate geometry from material.

## Presentation material

Source Learning (`experiments/presentation/01_slides/05_source_learning.png`) · Animation (`experiments/presentation/02_motion/05_source_learning.gif`)

Pair (`experiments/presentation/01_slides/06_pair.png`)

Speed (`experiments/presentation/01_slides/06_speed.png`)

## Implementation

[f_objects.py](../../scripts/f_objects.py) · [run_f.py](../../scripts/run_f.py) · [run_f2.py](../../scripts/run_f2.py) · [finish_f2.py](../../scripts/finish_f2.py) · [analyze_f2.py](../../scripts/analyze_f2.py)

[All phases](../README.md)
