# Experiment log

Prepared only. No tests, rendering, fitting, checkpoint deserialization or evaluation executed.
First gate is the CPU invariant suite followed by the small newcap_v1 orbit.
Inspect numerical differences and projection conventions before phase two.
Existing 3k newcap_v1 and lego_high white BJX hash fits are candidates.
The standard 12k Lego schedule includes earlier snapshots. The 30k-named
20-second Lego job is a budget-limited run, not a completed 30k fit.
Runtime commands, seed, input hashes and failure records belong to each run folder.
Phase One completed. Four CPU tests passed. Ran orbit newcap_v1 --ks 4 --taus 20 at 3000 and --at 1000, plus full grid --azimuths 12 at 3000. Ran test --ks 8 --taus 20 for newcap_v1, newcap_v2, newcap, lego_high, lego and materials. Ran val lego_high and test lego_high --ks 4 8 16 --taus 45. Ran orbit lego --steps 12000 --at 3000 and 12000. Rebuild tables with scripts/aggregate.py and fixed-location checkpoint comparisons with scripts/matched.py. See per-run manifests for exact arguments. Phase Two remains unstarted.

## Phase Two completed

36 white-background fits, 3,000 steps each, seed 206. All 3,426 held-out frame evaluations passed camera ID checks. Newcap restricted splits use 126/14/140. E fixes only density direction and F fixes both inputs to unit +X. Checkpoint probes verify invariance at 2,048 random positions per model. Matched A is the control. See phase2/summary.csv, views.csv, audit.csv and changes.png. Use these commands from NeRF_Benchmark in the core environment to reproduce in a fresh workspace.

    python experiments/color_extrapolation/scripts/queue_phase2.py newcap_v1 newcap_v2 lego_high newcap pos3b lego
    python experiments/color_extrapolation/scripts/report_phase2.py
    python experiments/color_extrapolation/scripts/check_phase2.py

E improved mean PSNR on five splits but lost 0.449 dB on restricted Lego. F won reverse-direction Newcap PSNR with high opacity leakage. B won Newcap V1. One seed only, no independent surface truth. No 12k extension or parameter search.
