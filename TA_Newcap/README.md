# Newcap V1 | frozen Instant-NGP evaluation

Use this folder as the working directory. No training or dataset download is required. The teacher approved this turntable task for the NeRF track. Use the entire folder. The .ingp alone has no silhouette filter.

## Quick check on CPU (Python 3.11)

~~~sh
python -m pip install -r requirements.txt
python evaluate.py
python means.py
~~~

This scores the included seed 206 RGB, alpha, depth and training-hull intersections (replay.npz) against all 140 references. It does not invoke the network. The second script summarizes recorded live measurements across all three seeds. The CSV, JSON and diagnostic image appear in out/. The included examples.png shows the same views.

## Render from weights

Tested on 64-bit Windows, CPython 3.11, RTX 5060 (SM 120), CUDA 12.8 PyTorch wheels, current NVIDIA driver and MSVC runtime. Use a fresh environment. The included headless pyngp extension is specific to this build. On another OS or architecture, use a compatible locally built NVlabs pyngp on PYTHONPATH and move the bundled .pyd aside. The alternative build path is untested. CPU replay is independent of pyngp.

~~~sh
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install lpips==0.1.4
python render.py
python evaluate.py --live --lpips
~~~

LPIPS v0.1 uses the pretrained torchvision VGG16 backbone and learned LPIPS calibration. First use downloads vgg16-397923af.pth (~528 MiB) unless cached under TORCH_HOME/hub/checkpoints. Omit --lpips for offline scoring. To repeat the three-seed result, also run

~~~sh
python render.py 207
python evaluate.py --live --seed 207 --lpips
python render.py 208
python evaluate.py --live --seed 208 --lpips
python means.py --live
~~~

## Reference results

| Run | Full PSNR dB ↑ | FG PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | IoU ↑ | Background opacity ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 206 raw |24.410|20.379|0.8835|0.1424|0.7266|16.35%|
| 206 hull |25.107|20.266|0.9301|0.0913|0.9704|1.35%|
| Three seeds raw |23.911|19.738|0.8765|0.1760|0.7283|16.26%|
| Three seeds hull |24.516|19.641|0.9246|0.1021|0.9704|1.35%|

Report the three-seed comparison. Seed 206 is the first replicate and is shown separately as a demo. All variants share the same fixed 6,000 target updates. Never use the retrospective peak table to select a training duration. Scores are per-view means on white sRGB, Gaussian SSIM with population covariance, LPIPS on [-1,1], masks and opacity thresholded at 0.5 for IoU. Small CUDA differences are normal. The evaluator flags drift above 0.03 dB or 0.003 for SSIM, IoU or leakage against the original logs.

Seed 206 took 9.72 s shared pretraining and 15.94 s target training. The warm render loop produced 143.59 FPS for RGB and depth, including transfer to host. Computing hull masks for all 140 cameras took another 1.12 s. Timing excludes model loading, saving and metric computation. See reference/timing*.json for individual runs.

## Data and implementation

The lower ring is shuffled with Python seed 206, reserving 14 views for validation and 126 for fitting. The 140 upper views are test only. The board counts as foreground. transforms.json records training camera IDs and intrinsics. Its original PNG paths are metadata only. inputs.npz contains the resized training silhouettes and test targets. prepare_inputs.py optionally rebuilds these arrays from the original processed Newcap tree with Lanczos resizing to 128 by 153. render.py verifies the split before loading 6000.ingp (other/ contains the two replicates). The source decoder came from 3,000 alternating updates on our geometric and reflective objects. We initialized a fresh target grid, used a white background and perturbed the color direction by up to 15 degrees during training. Experiment labels 206-208 map to native seeds 1337-1339.

common_eval.hull carves a 96 cubed grid using dilated training silhouettes, tolerating one contradiction. Rays missing the grid at all 192 samples are cleared to white with zero opacity. This changes the output silhouette. It cannot recover interior texture or prove better geometry. Only evaluate.py reads test colors and masks for scoring.

![Two diagnostic views](examples.png)

The first row (240, FG 19.439 dB) shows mottling on the checkerboard. The lower views give limited evidence about the top surface and the hull preserves errors inside it. The second row (244, IoU 0.9589) shows remaining boundary errors. A finite voxel grid and dilated masks allow some extra support near edges. These are plausible contributors. Depth is displayed from dark to light using each view's 2nd and 98th percentiles on retained foreground. Errors are absolute RGB differences scaled by three.

## Credits

The model was trained by the team. The supplied pyngp binary derives from [NVlabs Instant-NGP](https://github.com/NVlabs/instant-ngp/tree/abe236ee00cf90cfca6e36e65c00435d5b21f50a), covered by LICENSE.txt for non-commercial research and evaluation. Dependency notices are in notices/. The team modified the CUDA training direction, exposed decoder transfer and seed controls, and wrote the split, native adapter, hull and evaluation scripts. torch_utils.py comes from the team repository The-BJX/NERF_study at e468cdd. LPIPS uses [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity).
