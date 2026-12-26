# Tracks A–C | Research implementation

See the research guide for measured results and the settings used.
The runner expects the existing Windows benchmark checkout, BJX repository,
processed data, split manifests and core environment. Run from NeRF_Benchmark
only when experiments are authorized. No automatic batch, download or scheduled job.

## Interface for a future run

PowerShell examples, intentionally not executed

```powershell
$p = "environments/core/Scripts/python.exe"
$runner = "scripts/transfer/tracks.py"
& $p scripts/transfer/test_tracks.py
& $p $runner S0 newcap_v1
& $p $runner S5 newcap_v1
& $p $runner S7 newcap_v1 --filter free --eta 0
& $p $runner S7 newcap_v1 --filter free --eta 1
& $p $runner P0 lego_high --scratch-as P6 --views 10 --steps 300
& $p $runner P6 lego_high --sources chair materials --only-pretrain
& $p $runner P6 lego_high --sources chair materials --views 10 --steps 300
& $p $runner C0 lego_high --density S5
& $p $runner C1 lego_high --transfer P6 --sources chair materials
& $p $runner C2 lego_high --transfer P6 --sources chair materials
& $p $runner C3 lego_high --transfer P6 --sources chair materials
& $p $runner C4 lego_high --transfer P6 --sources chair materials
```

Selection is manual. C0 S5 and P6 are examples, not recommended winners.
Use validation only to choose methods and settings. Repeat the exact selected
command with --evaluate for terminal test scoring. Finished weights are reused.
S7 loads the matching original H1 overnight directory (override with --h1),
builds the filter and only renders if --evaluate is present. Use eta 0 as a
same-checkpoint control. S7 does not use a new S0 fit. No test-time adaptation.

## A | Density

All S runs retain spatial H1 density, random batch backgrounds, 0.1 opacity
MSE and batch elevation jitter. S0 reimplements the H1 forward path. Check
against historical H1 before claiming numerical parity. S1–6 sample uniformly
in the target bounding box with a separate generator. Optical thickness uses
the box diagonal divided by 128, independent of renderer sample spacing.

| Case | Regularizer |
|---|---|
| S0 | No additional penalty |
| S1 | Mean reference optical thickness |
| S2 | Mean log(1 + thickness) |
| S3 | Log penalty weighted by squared invisibility |
| S4 | Log penalty weighted by exponential decay in maximum local contribution |
| S5 | Linear thickness in mask-confirmed free space |
| S6 | S5 plus weaker log sparsity in hidden regions outside free-space evidence |
| S7 | Inference-only exponential attenuation using free or hidden confidence on both passes |

Visibility is a proxy. It uses maximum transmittance over all in-frame training
cameras and stops one reference interval before each point. It uses midpoint
integration inside the box through a detached 48³ density cache with EMA 0.8.
S4 uses local reference opacity rather than neighborhood mass. No projection
means zero evidence, including for S3 and S4. S1 and S2 remain global.
Background votes use a dilated foreground mask, threshold 0.05 and soft
confidence. Hidden surfaces can be legitimate. Report holes and foreground
recall alongside leakage. S7 interpolates a cached multiplier, preserves
points outside the box and leaves checkpoint files unchanged.

Defaults are exploratory. Warm-up is 20% of adaptation. Regularization runs
every fifth step with its weight multiplied by five. Cache updates happen at
the first active step and active multiples of --refresh. Use --interval 1
for dense updates. --sparse, --free and --prior control distinct terms.

## B | New-object adaptation

| Case | Initialization and update |
|---|---|
| P0 | Random field. Use --scratch-as P1 through P8 for matched architecture and units |
| P1 | Sequential fine-tuning on sources in argument order, transferring the final complete field |
| P2 | Shared decoder, fresh target hash grid, frozen target decoder |
| P3 | Shared decoder with slow target updates, fresh fast grid |
| P4 | Shared Fourier coordinate prior plus object-local residual grid |
| P5 | Shared prior with shape and texture codes only, grid unused |
| P6 | P5 plus fast local residual grid |
| P7 | First-order meta-learning of P6 initialization with random disjoint support/query views |
| P8 | Same with strictly lower source training elevations for support and higher ones for query |

P2–6 round-robin across sources with independent CPU-backed fast weights
and Adam moments. Only slow parameters transfer. P7–8 clone the full field,
take --inner Adam updates, then copy query gradients to the initial parameters
without differentiating through the inner optimizer. One --presteps unit means
one episode for P7–8 and one batch otherwise. Compare time and ray budgets,
not just episode counts. P8 requires actual elevation diversity. No query
ever comes from source validation, source test or any target camera.

--fast (0.01) controls grid and codes. --slow (0.001) controls shared heads
and prior. --outer controls meta-updates. Use --anchor 0 to remove the
pretrained decoder anchor. --code and --residual control latent and grid
parameter L2, respectively. Grid L2 is a proxy for residual feature energy.
Adaptation uses a decaying learning rate. --views selects a repeatable
subset of the target training partition. Validation history includes zero
and several short adaptation milestones. Each independent target starts
from immutable shared weights, never from a previous adapted target.

Objects are centered and isotropically scaled by their bounding cubes.
Real coordinates rotate 180 degrees about X to align up. No semantic yaw
registration is inferred. Align objects before geometry transfer. The
existing heterogeneous scenes are pilot material only. For generalization,
reserve independent physical objects and categories. --aliases accepts
a JSON dictionary from dataset directory names to physical identities.
The runner checks dataset identities and resolved image paths. Declare
copies under different paths explicitly. Never use the same object as both
source and target, even with different splits. Full and high splits of the
same benchmark dataset already share a directory identity.

## C | Composition

C0 repeats the chosen S1–6 with H1. C1 uses the selected pretrained P variant
alone. C2 adds S5. C3 uses a frozen source prior on hidden regions, excluding
free-space evidence. C4 combines S5, the prior and H1 target jitter.
C3–4 require P4–8. The teacher drops the local residual and conditions on
the current detached shape code when present. The penalty is squared
log-thickness disagreement with a fixed confidence coefficient. No learned
uncertainty calibration is assumed. C4 enables jitter on the target by
default. --jitter explicitly enables it during source training and adaptation
for B and C1–4. Keep flags identical across comparisons, and include C2/C3
with jitter to separate augmentation effects. P0 vs S0 also isolates jitter.

## Records and limitations

Outputs live in experiments/transfer with shared initialization records under
shared/. Commands, local script digests, data identifiers, frame logs,
validation history, recovery states, weights and optional shared score.py
results are separate from earlier work. Test renders go to results/images.
Use the same command to resume from the last saved boundary. Changing
local transfer scripts changes run identities. Rebuild under a fresh output
root if external models, processed inputs or dependencies change in place.
Use only trusted local checkpoints. The GPU lock serializes these jobs.
The 8 GiB disk guard checks between save boundaries, not continuously.

Before large runs check H1 parity, source isolation, held-out frame logs,
finite gradients, memory and wall time. CPU synthetic checks are partial.
The shared scorer covers RGB, LPIPS, silhouette and leakage. Matched-pixel
geometry, independent depth truth and statistical comparisons across seeds
remain separate analyses. No new dataset or pretrained weights are included.
