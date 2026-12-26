# AI206 · Reconstructing unfamiliar views

Start with the [six-phase research guide](RESEARCH.md) or [browse the phase folders](research/). The local animated talk (`experiments/presentation/Present.html`) and PDF (`experiments/presentation/AI206.pdf`) are generated from saved experiments. The instructions below cover the initial benchmark.

## Research extensions

- [Extended comparisons and animation workflow](SHOWCASE.md)
- [Native Instant-NGP and Gaussian splatting experiments](NATIVE_EXPERIMENTS.md)
- [Renderer differences and study limitations](experiments/native_port/README.md)
- [Signed color correction](experiments/signed_color/README.md)
- [Selected aggregate measurements](docs/measurements/)

The tables are snapshots of local experiments. Reproduction requires the external repositories, compiled dependencies and processed datasets. Generated galleries, captures and weights stay local. Paths in backticks refer to local artifacts.

Work from this directory on Windows. No cloud jobs or remote writes. The original checkout and captures stay separate. Read [methods](docs/methods.md) before comparing scores. Start with the [comparison](results/COMPARISON.md), [research findings](docs/findings.md) and [experiment log](EXPERIMENT_LOG.md). Review the [pilot table](results/summary.csv), [common-view comparison](results/matched.csv) and [selected figures](results/figures). Running the benchmark locally generates `PROGRESS.md`, orbit videos and detailed metrics. Full precision records live under results/metrics, one JSON per run, including the exact command, status, split, seed, source revision, timings, checkpoint path, training trace and test image IDs. A failed or running record is not a result.

## Restore the environment

Use Python 3.11 and Visual Studio x64 tools 14.44. Run the PowerShell blocks from `NeRF_Benchmark/`. On a fresh checkout, create the local directories and clone the [pinned repositories](docs/commits.txt). The Windows build commands below also use nvdiffrast.

```powershell
New-Item -Force -ItemType Directory -Path repos,datasets/original,experiments | Out-Null
$sources = Get-Content docs/commits.txt
$sources += 'nvdiffrast 253ac4fcea7de5f396371124af597e6cc957bfae https://github.com/NVlabs/nvdiffrast.git'
foreach ($source in $sources) {
  $name, $revision, $url = $source -split '\s+'
  $repo = "repos/$name"
  if (Test-Path $repo) { throw "Already exists. Verify $repo at $revision before continuing." }
  git clone --no-checkout $url $repo
  if ($LASTEXITCODE) { throw "Clone failed for $name" }
  git -C $repo checkout --detach $revision
  if ($LASTEXITCODE) { throw "Checkout failed for $name" }
  git -C $repo submodule update --init --recursive
  if ($LASTEXITCODE) { throw "Submodule setup failed for $name" }
}
```

Install dependencies and build the extensions.

```powershell
uv venv environments/core --python 3.11
$py = "environments/core/Scripts/python.exe"
uv pip install --python $py -r environments/core.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
conda create -y -p "$PWD/environments/cuda" --override-channels -c nvidia/label/cuda-12.8.1 -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 cuda-nvrtc-dev=12.8 libcurand-dev libcusparse-dev libcublas-dev libcusolver-dev
New-Item -Force -ItemType Directory environments/tmp,environments/torch/hub/checkpoints
curl.exe -fL https://download.pytorch.org/models/vgg16-397923af.pth -o environments/torch/hub/checkpoints/vgg16-397923af.pth
scripts/build.cmd
scripts/fields.cmd
scripts/metadata.cmd
scripts/ngp.cmd
```

The scripts scope CUDA and compiler variables to the child shell. They use Windows Visual Studio Community 18 paths. Build with one worker to limit memory. Dependencies and binaries are deliberately excluded from source control.

## Prepare data

For the full benchmark, copy `pos3b_nerfstudio(1).zip` and `new_dataset.zip` into `datasets/original/` as `pos3b.zip` and `newcap.zip`. Keep these captures private. Do not replace an already processed archive. Each processed meta.json records its archive hash. Download the public scenes with the following commands.

```powershell
$py = "environments/core/Scripts/python.exe"
New-Item -Force -ItemType Directory -Path datasets/original | Out-Null
foreach ($s in 'lego','chair','materials') {
  if (Test-Path "datasets/original/$s.zip") { continue }
  curl.exe -fL "https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/blender/$s.zip" -o "datasets/original/$s.zip"
  if ($LASTEXITCODE) { throw "Download failed for $s" }
}
& $py scripts/prepare.py lego chair materials
```

For a public-only smoke test, stop after this block. The full audit requires the Pos3b archive.

```powershell
& $py scripts/run.py hash lego --steps 100
```

## Run and resume

The full sequence requires both capture archives and the prepared synthetic scenes. Reporting refreshes tracked tables and figures. Use a separate checkout to preserve the published snapshots. The movies stage renders all five orbits.

```powershell
$py = "environments/core/Scripts/python.exe"
& $py scripts/prepare.py newcap pos3b
& $py scripts/audit.py
& $py scripts/run.py hash lego --steps 100
& $py scripts/batch_run.py
& $py scripts/stages.py fields time long movies
& $py scripts/validation.py
& $py scripts/evidence.py
& $py scripts/final_panels.py
& $py scripts/report.py
& $py scripts/audit.py
& $py scripts/status.py
```

Reissue the recorded command to resume the latest atomic checkpoint. Completed runs are skipped. Only restore locally generated checkpoints. A GPU lock serializes training, scoring and movie generation. Failed jobs leave a traceback and the batch proceeds. Keep at least 7 GiB disk free. The 100-step jobs are validation-only integration checks. Jobs above 300 steps automatically score every test frame at the end. Models that use original repository field classes have separate IDs from representation pilots. Never combine budgets or resolutions in a single ranking.

For example, run an individual 3k Graphdeco job with `& $py scripts/run.py graph newcap`. The configuration is encoded in the arguments of scripts/run.py. The full JSON under results/metrics is authoritative. Each folder under results/images uses the original frame index in processed metadata. The figure comparison uses the same first test image across models with the central half enlarged. Error colors map mean absolute RGB error from 0 to 0.5. Depth colors map Z from 2 to 6 on Blender and 0.16 to 0.40 m on real data, opacity from 0 to 1. Cross-view scores use nearest camera centers and a 5% relative Z gate. Report correspondence coverage alongside mean RGB discrepancy. Virtual paths contain no PSNR, SSIM or LPIPS.

[Project structure and main functions](docs/structure.md)

## Optional per-batch background experiment

Use `--random-bg` to draw one uniform RGB triplet per optimizer update. The seed
and step determine the color, so resuming preserves the sequence without changing
ray sampling. Both NeRF passes share the same color. A 3DGS batch is one image.
Training uses the soft mask to remove the existing white contribution and add
the sampled color. This assumes white-composited input RGB. Native pyngp uses
straight RGBA training PNGs and handles compositing internally in its own color
pipeline. Its per-ray randomization stays disabled. Validation and tests stay white.

From the benchmark directory, choose an individual job or replay existing fits.
These examples are alternatives. The last training command can take substantial
time and disk space.

```powershell
$py = "environments/core/Scripts/python.exe"
& $py scripts/run.py graph lego --steps 100 --random-bg
& $py scripts/nv.py lego 100 --random-bg
& $py scripts/random_bg.py --split lego --method graph hash nv
& $py scripts/random_bg.py --group all
```

The queue needs the local white-run JSON files in `results/metrics/`. It defaults
to completed 3,000-step pilots. Use `--group long` or `--group time` for the
other schedules. Single jobs work without prior white-run records. Use
`--report-only` with the same selection to compare existing runs without training.
Checkpoints and image directories use a `-randbg` suffix. Records and paired
CSVs live under `experiments/random_bg/`. Deltas are random minus white.
Look for positive IoU changes and negative background leakage changes while
checking foreground PSNR and LPIPS. Mask errors and white-edge quantization
can affect the result. This is a proposed ablation with no measured outcome yet.
