# AI206 • Animated research archive

Full gallery (`experiments/showcase/index.html`) · Talk highlights (`experiments/showcase/Present.html`) · Portable highlights (`experiments/showcase/Presentation.zip`) · [Presenter guide](experiments/showcase/Guide.txt) · [Test means](docs/measurements/showcase/test.csv) · [Paired changes](docs/measurements/showcase/differences.csv) · Validation (`experiments/showcase/validation.csv`) · Per-camera data (`experiments/showcase/per_camera.csv`) · Audit (`experiments/showcase/verification.csv`)

Open the gallery locally in a browser. Select a study and media type, then search by method or dataset. The compact package contains the highlights, stills and tables. The full gallery depends on the local experiment archive. See [the research map](RESEARCH.md) for the historical studies and [implementation notes](docs/methods.md) for deviations from upstream.

## Reproduce from NeRF_Benchmark

These commands use the existing local core environment, compiled backends, datasets, archived results and source checkpoints. The first group uses the GPU. Completed training cells skip on restart. An interrupted cell restarts its own schedule. Do not combine new and historical runs into one ranking. The added runs use one seed per backend and one update budget with unequal compute. The guide explains scenario, mask and density definitions.

~~~powershell
$p = "environments/core/Scripts/python.exe"
$env:SHOW_SCENES = "newcap_v1 lego"
& $p scripts/show_queue.py gs_white gs_random gs_jitter nv_white nv_random scratch jitter P2 F6
& $p scripts/show_queue.py gs_rows G3 G3T G5 G5T F6T
$env:SHOW_SCENES = "newcap_v1"
& $p scripts/show_queue.py ku hash tu ru nu classic
& $p scripts/show_continual.py
& $p scripts/show_sources.py
~~~

The second group assembles recorded frames and tables. The final packaging step reads the verified run manifest. Keep the guide in experiments/showcase.

~~~powershell
& $p scripts/show_archive.py
& $p scripts/show_motion.py
& $p scripts/show_traces.py
& $p scripts/show_pairs.py
& $p scripts/show_charts.py
& $p scripts/show_publish.py
& $p scripts/show_verify.py
& $p scripts/show_publish.py --package
~~~

## Evidence

- New runs (`experiments/showcase/`) contain a per-run result.json with splits, measured history and test results, loads.jsonl with actual frame identifiers, 3,000 and 6,000 snapshots and raw captures. Native CUDA records the training image manifest. Its internal ray schedule is unavailable.
- Synchronized views (`experiments/showcase/pairs.csv`) record the exact source paths and common camera IDs. Every displayed reference is checked pixel for pixel.
- Archive catalog (`experiments/showcase/catalog.csv`) lists stored camera sweeps, training movies, traces, probes, charts and their available sources. The gallery includes the original presentation highlights.
- The Step 500 and 3,000 opacity resets belong to the Gaussian schedule. Keep the sharp temporary dips in the movies. The source replay of G5 adds 300 calibration steps to 3,000 direct steps. Source replays are for visualization. Target comparisons use the original pretrained checkpoints.
- E0–E4 sweeps restore per-object fitted checkpoints, before any later inheritance. See the separate retention table for inherited decoder behavior. Historical runs without images over time have curves or camera sweeps where available. No image interpolation is used.
