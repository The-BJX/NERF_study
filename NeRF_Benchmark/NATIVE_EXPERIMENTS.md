# AI206 · Native renderer follow-up

Interactive gallery (`experiments/native_port/index.html`) · [Study notes and feasibility map](experiments/native_port/README.md) · Portable presentation (`experiments/native_port/Native_results.zip`) · [Summary](docs/measurements/native_port/results.csv) · [Paired changes](docs/measurements/native_port/differences.csv) · [Verification](docs/measurements/native_port/verification.csv)

## Reproduce locally

Run from NeRF_Benchmark in PowerShell. Use the existing local core environment, Visual Studio C++ tools, CUDA 12.8 toolkit, NVIDIA source checkout and working Ninja release build in environments/ngp. Builds generate separate native_lab and native_direct folders and reuse the existing release object files. The original repositories and binary stay in place. The scripts rely on the current checkout and fail if required source anchors change. The direct build generates the same patches plus field-level training bindings.

~~~powershell
$p = "environments/core/Scripts/python.exe"
cmd /c scripts\native_build.cmd
cmd /c scripts\native_direct_build.cmd
& $p scripts/native_lab.py check
& $p scripts/native_queue.py
& $p scripts/native_direct.py
& $p scripts/native_graph.py
& $p scripts/native_signed.py
& $p scripts/native_stock.py
& $p scripts/native_present.py
& $p scripts/native_verify.py
& $p scripts/native_verify.py --pack
~~~

The source objects and processed splits already exist locally. Gaussian comparisons reuse the seven existing 6,000-update controls in experiments/showcase. See [previous run commands](SHOWCASE.md). No additional dataset download is needed. Training skips completed result.json records. An unfinished cell restarts its own fit. Run native_present.py again after completing cells to update the aggregate tables and gallery. The verification stage expects the complete experiment matrix. Source models are separate NVIDIA .ingp snapshots. Their names P2 and F6 refer to the training objects, not decoder compatibility with the PyTorch runs.

## Inspect one comparison

For native_port/newcap_v1-hybrid_tau, result.json lists frame IDs, parameter hashes, source checkpoint, validation history and held-out metrics. loads.jsonl and transforms.json record file access and the training-only camera manifest. The 3000.ingp and 6000.ingp snapshots preserve inference parameters. The corresponding test RGB, masks, errors and depths are under results/images/port_newcap_v1-hybrid_tau. Cross-view diagnostics are in experiments/native_port/geometry. For matched controls change the suffix to hybrid_mask or hybrid. Test evaluation is separate from fitting. Prior Gaussian baselines are referenced in place.

The local presentation package contains media and tables. The heavier training checkpoints, raw camera renders, native extension builds and datasets stay outside the ZIP.
