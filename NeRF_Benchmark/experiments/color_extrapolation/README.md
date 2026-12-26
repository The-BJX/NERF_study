# Fixed-density color extrapolation study

See the research guide for recorded outcomes. All paths below assume the
NeRF_Benchmark working directory and its existing Windows environment. This workspace
contains versioned scripts and local outputs. Keep private images out of Git.
The scripts create their own output folders when invoked. Never load untrusted resume files.

## What the implementation measures

The BJX PyTorch hash-grid model in repos/BJX/nerf_lab/instant_ngp/model.py
normalizes xyz into a cube and interpolates multiscale hash features. Its forward
method concatenates these with sinusoidal features of **unit camera-to-point**
directions before lin0 and the hidden layers. The shared hidden vector goes to
softplus(head_density) and sigmoid(head_color). Despite the class docstring,
both outputs can depend on the direction. The NVlabs pyngp engine is outside this study.

scripts/run.py constructs OpenCV camera-to-world rays, clips them to a sphere and
calls common/volume.py. It uses 32 coarse intervals (33 samples), then 16 importance
samples from detached coarse weights. Evaluation is deterministic. The last
interval has length zero. Alpha = 1-exp(-sigma*dt), transmittance is the exclusive
product of 1-alpha+1e-10 and weights are alpha times transmittance. No textured sky,
mask prior or hull is enabled. Residual transmittance is composited onto white.
The fixed-density probes only change the final color queries. Sample locations
and final weights are captured from the original two-pass forward call and reused.
The hash features are evaluated once more and shared among the probes.

For world up u, let d point from camera to point. Its elevation is
atan2(d dot u, norm(d_xy)). For a training camera c and scene target o, use
d_train = normalize(o-c). The training ray elevation is the negative of the
camera's elevation. Up is -Z for real data and +Z for Blender. The projected
direction preserves horizontal azimuth. Exact vertical rays have no unique azimuth.

- A uses the original renderer. B projects to median training center-ray elevation.
- C clamps to the center-ray interval. This global approximation ignores pixel
  footprint, field of view, gaps between training elevations and occlusion.
- D averages the **post-sigmoid colors** of the nearest 4, 8 or 16 camera-to-sample
  directions by angle. The same points, spatial features and weights are used.
  These are candidate directions, with no claim of visibility or supervision.
- E uses q=exp(-0.5*(gap/tau)^2) in radians. Range uses distance outside
  the center-ray interval and B as reference. Point uses the nearest camera
  direction at x for both gap and reference. These are two different reference
  choices, so their difference cannot isolate confidence alone. No visibility-aware
  variant is claimed. No estimate of previously unseen surface area is made.
- F uses gray 0.5 on the same white background, giving 1-0.5*opacity. It is a
  visualization of opacity. It cannot reveal the ordering of density along a ray.
- G and H save common opacity, weighted distance sum, conditional mean distance,
  and conditional variance sum(w*(t-mean)^2)/sum(w). This is spread in ray
  distance squared, not variance of the weights themselves. Opacity <=0.05
  invalidates conditional moments. PNG depth uses the scene near/far bounds.
  No normals are supplied by this renderer.

Each record reports absolute errors. The reconstructed integrator and original
color path must agree within 2e-6. The shared tensors must remain bitwise equal
under a maximum absolute error check (zero tolerance). These are checks on
shared state, not independent estimates of physical geometry. The separate sigma
probe varies direction at fixed points and is never passed into compositing.

## Commands for later use

```powershell
$py = "environments/core/Scripts/python.exe"
$root = "experiments/color_extrapolation"
$study = "$root/scripts/study.py"
$report = "$root/scripts/report_color.py"
& $py "$root/tests/test_probe.py"

# First real diagnostic with reduced cost. No held-out target is used.
& $py $study orbit newcap_v1 --ks 4 --taus 20
& $py $report "$root/metrics/newcap_v1-hash-128-3000-206-512/3000-orbit-4-k4-t20" --video

# Predeclared conventional, restricted and validation probes
& $py $study val lego_high
& $py $study orbit newcap_v1 --azimuths 12
& $py $study orbit lego --steps 12000 --at 3000
& $py $study orbit lego --steps 12000 --at 12000
& $py $report "$root/metrics/lego-hash-128-12000-206-512/3000-orbit-4-k4_8_16-t10_20_30_45" "$root/metrics/lego-hash-128-12000-206-512/12000-orbit-4-k4_8_16-t10_20_30_45"
```

Run the report on a complete validation directory to save family-specific tau choices
by mean foreground PSNR. Use the full predefined grid for selection. Freeze the
choice before opening test measurements. The real existing checkpoints have no
validation frames. Use a prespecified tau (20 degrees) and K (8) for them or train a
fresh base using the reserved holdout. Avoid selecting by the test results.
The reserved real holdout estimates seen-elevation performance only.
The low-elevation Lego split already has 35 validation cameras, 37 training
and 31 high test cameras. This is the existing RapNeRF-inspired protocol.
Do not compare different checkpoint schedules as if they were one learning curve.

```powershell
& $py $study test newcap_v1 --ks 8 --taus 20
& $py $study test newcap_v2 --ks 8 --taus 20
& $py $study test lego_high --ks 8 --taus 20
# Optional Pos3b baseline when no compatible checkpoint exists
& $py $study train pos3b --variant base
& $py $study test pos3b --fresh --ks 8 --taus 20
```

## Phase two, only after reviewing isolation checks

For fresh real fits, the same deterministic 10% holdout is removed from the
original training pool before any fitting. All variants start from the same seed,
use identical sampling and train on white. Base is the BJX objective. Constant
uses a fixed unit direction for color. Azimuth removes elevation for color.
Both still evaluate sigma with the actual direction. Angular uses a 15-degree
shift toward higher camera elevation (lower for newcap_v2). The regularizer is
the detached-weight average of channel-mean squared deviation from a detached
observed RGB teacher, normalized by total weight. The shifted branch detaches
the hash features to avoid directly smoothing the grid. Shared hidden parameters
can still change density. This design tests a training interaction. It cannot
guarantee direction-independent density or direction-independent rendered images.

```powershell
foreach ($v in 'base','constant','azimuth','angular') {
  & $py $study train newcap_v1 --variant $v
  if ($LASTEXITCODE) { throw "Training failed for $v" }
  & $py $study val newcap_v1 --fresh --variant $v --baseline-only
}
# After validation, evaluate frozen models with matching --variant and --lam.
& $py $study test newcap_v1 --fresh --variant base --baseline-only
```

Only angular uses --lam (default 0.01). Alternatives 0.001 and 0.1 are for
validation. Keep 3k pilots separate from extended --steps 12000 fits.
The CLI does not automatically schedule or promote any run.

## Records and limits

The metrics tree groups outputs per run and camera, keeping images and maps
together. Frame records are written last for restart. The training folder
holds atomic resume state, history and inference weights. Pass a training
directory to report_color.py to draw its curves, or one or more complete
evaluation directories to plot results and compare the first matched pose.
Video columns follow record.metrics order, one orbit per elevation. Changes
are mean absolute RGB times four in the PNG. Sensitivity uses up to 512
high-weight samples per image and 2-degree increments at fixed azimuth;
derivatives are RGB norm per radian. Each checkpoint selects its own peaks.
Use shared world coordinates for any future strict cross-checkpoint point comparison.

Component times measure synchronized baseline and extra query work. They exclude
some shared computations and cannot be added to infer standalone variant FPS.
Total diagnostic time includes invariant checks and GPU synchronization.
Real and synthetic held-out photographs get quality scores. Virtual cameras
only get diagnostic signals. Keep enough disk space for PNGs and raw arrays.
The full grid can be costly. Start with the small orbit command and check storage.
