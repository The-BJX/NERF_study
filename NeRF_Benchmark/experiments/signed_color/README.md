# Signed RGB residuals with frozen density

From NeRF_Benchmark in PowerShell

    $p = "environments/core/Scripts/python.exe"
    & $p scripts/signed_color.py
    & $p scripts/signed_report.py

Both targets selected the original 6,000-step PyTorch scratch fit by highest mean full-image validation PSNR among nine paired transfer-architecture checkpoints. See selection.json. This is a trained baseline. The native CUDA renderer does not expose the required independent color training interface. Gaussian splatting is a different representation.

The second field consumes frozen hash features, view direction, baseline RGB and three sine/cosine bands of normalized 3D position. Two 48-wide SiLU layers predict three signed values. The final layer starts at zero. Each sample adds 0.15 times tanh(output) to the frozen color and clips to [0,1]. Image-space squared error learns signed corrections through volume compositing. The original mask term is constant with fixed density. Both arms use Adam at 0.001, 512 rays, seed 206, shared training frame prefix and random backgrounds. The control trains only the original final RGB layer. Synchronized wall time excludes validation, checkpoints and testing, with 10-step granularity. Time matching does not imply identical arithmetic work.

Each scene stores validation selection, role logs, fit metadata, trainable weights and full test results. final.pt contains just the added field or original head weights. Source checkpoint paths and digests are in fit.json. Reuse the matching baseline. Inference checks require exact equality of all test opacity and depth arrays. The 24-frame animations sample the same cameras at each fixed fit. Differences are magnified from saved 8-bit images. Summary metrics use floating-point renders. Single seed, fixed final budget, no test-driven tuning.
