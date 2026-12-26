# Track D | Residual adaptation

The commands assume NeRF_Benchmark as
the working directory and the existing core environment. Use check_d.py first.
It performs two temporary in-memory optimization steps per ordinary variant.
It skips the historical fixed-grid diagnostic. Check that separately against its
chosen grid. The checks require a GPU, local data and the pinned checkpoint.

## Fixed protocol

Use experiments/transfer/shared/d3e84a76e879c1b3/initial.pt for every case.
Both the byte digest in experiment.py and loaded slow tensors must match.
Seed 206 first, then 207 and 208 for confirmation. Compare grid_sha256 between
fresh runs, frame sequences in history.json and paired validation/test IDs.
R3-frozen-grid intentionally needs an already adapted P2 ID via --fixed, e.g.
tracks-P2-newcap_v1-e0d55406f62b60dd for V1 seed 206 at 3k. Its grid is frozen
and its adapter-only budget is additional. Do not include it in fresh starts.

The 14 core rows are P2, P3-M, P3-U, P2-J, Linear, LoRA-8, R0-M, R1, R2, R3,
R4-M, R5, R6 and R7. Use newcap_v1, newcap_v2 and lego_high, in order.
Use independent 300 and 3000 schedules, then 12000 on selected cases.
P3-M includes the historical anchor. P3-U omits it. Both unfreeze P2.
R0-M implements exact paired-SiLU output initialization without a bypass.
R2 shares its nonlinear down projection. R3 has a color-only logit correction.
R4-M uses independent width-8 branches. R5 uses a detached-input scalar gate
initialized to effective strength one. R6 penalizes off-angle corrections
according to detached support. R7 jitters both baseline and residual appearance.

Secondary rows include R0-random, R1-density, R2-original, R3-original,
R3-stop, R3-frozen-grid, R4-full, R4-symmetric, R5-constant, R6-gated,
R7-R, R7-angular and R7-width with --width-d 4, 8, 16 or 32.
R5-constant duplicates R3 by design. R7-angular uses residual smoothness
instead of jitter. R7-R jitters the correction only. R4-symmetric equalizes
output strength only. Use --geo-lr 0.001 for equal learning rates too.
R2-original shares a single block at adapter LR. R0 maps to all four logits
but consumes density from the fixed-direction evaluation only.

Use --rc and --rg for optional weighted logit and log-thickness regularization
on detached features. Both default to zero. --gate-penalty defaults to zero.
--coverage and --angular default to 0.001. R6 support begins after 100 steps,
refreshes every 500 and uses training masks and expected depths from P2
on the current grid. Votes use a 32 cubed lattice, 19 elevation bins, 15 degree
Gaussian kernel and detached moving average. This is estimated evidence only.
R6-gated keeps the last cache for inference. R6 and R7-angular use auxiliary
offsets of plus or minus 15 or 30 degrees. R7 jitter follows the original
batch rule. Validation-only selection. Keep test scoring off until comparisons
are fixed. Shared score.py writes white-background test images.

## Future invocation examples, not executed

```powershell
$p = "environments/core/Scripts/python.exe"
& $p scripts/track_d/check_d.py
& $p scripts/track_d/experiment.py P2 newcap_v1 --steps 300
& $p scripts/track_d/experiment.py R3 newcap_v1 --steps 300 --diagnostics
```

Repeat identical arguments to resume. Append --evaluate for final scoring,
--diagnostics for post-fit training-only probes, --grid-reference P2_RUN_ID
with diagnostics for indirect drift, and --without-adapter with --evaluate
for a second residual-disabled sweep. Compare completed IDs using
compare_d.py BASELINE_ID TRIAL_ID. This writes per-frame depth pairs and
first observed validation threshold times. The default thresholds are
15, 18 and 20 dB. Times exclude validation and periodic serialization.
A null time means the threshold was not reached at recorded checkpoints.
Compare R7 against P2-J, R3 against P2, and calculate the paired interaction.
Historical targets are exploratory. No automatic winner or test selection.

Results live under experiments/track_d. The latest resume.pt includes model,
adapter, optimizer, RNGs and support. Preserve separate schedule IDs.
Source hashing covers this directory only. Keep upstream code unchanged.
Diagnostics use a small training subset and one batch for gradient cosine.
R3-stop Jacobians describe the backward rule, not finite differences.
Self-consistency cannot establish true depth. No initial rank, gradient,
runtime, memory or output equivalence claims have been experimentally verified.
