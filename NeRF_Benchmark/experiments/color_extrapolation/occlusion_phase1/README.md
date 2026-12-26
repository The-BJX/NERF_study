# Phase One | Occlusion diagnostics
Run from NeRF_Benchmark in PowerShell. Completed JSON records are reused. Run confirmation after all records exist.

    $p="environments/core/Scripts/python.exe"
    $r="experiments/color_extrapolation"
    & $p "$r/scripts/occlusion.py" newcap_v1 newcap_v2 lego_high
    & $p "$r/scripts/occlusion_confirm.py"
    & $p "$r/scripts/occlusion_summary.py"

H1 BJX hash model, 3k seeds 206/207/208, 12k seed 206 independently fitted. Checkpoint SHA256 and split indices in each JSON. No weight updates. Training IDs and archive identifier checked against config. Probe RNG 1234. One fresh training-style batch per training camera (256 foreground plus 256 uniform, random batch background, elevation jitter, mask loss). Per-ray loss summed, equivalent to multiplying batch-mean gradients by batch size. Local output derivatives only. Real renderer with 32+16 samples, zero lengths excluded. RGB derivative checked analytically and first test render per fit checked against original. Bins in JSON give [count, mean alpha, mean RGB gradient norm, mean absolute density gradient, mean interval length]. Visible T>=.5, partial [.1,.5), dim [.01,.1), hidden <.01. Occupied alpha>.01. Differences in alpha, step length and residuals affect ratios.

For up to 32 hidden occupied foreground samples per training camera, project into 16 fixed randomly selected training cameras excluding self. Compare strongest local gradients per channel type within 2% scene diameter on projected rays with visibility >.5 and nearby rendering weight >.25. Maxima need not coincide. Visibility estimated at nearest deterministic depth sample on containing pixel, foreground mask required. Nearby gradients are proxies for supervision, not exact parameter updates.

Held-out white renders use up to 256 sampled foreground pixels per test frame, opacity >.9 only. Peak-weight point projected to same 16 references. Support requires T>.1 and nearby weight >.25. Weak = zero supporting cameras, strong = at least two. Thickness = weighted depth variance normalized by diameter squared. Paired delta compares weak vs strong MSE within frames on mask >.99. all_views.csv rechecks every candidate with max T<.01 against all training cameras. No missing projections. NPZ test columns are RGB MSE, depth variance, frame index, pixel index, mask. best and support arrays start with hidden probes then test points. hidden columns xyz, source index, color and density gradients. alt columns are corresponding neighborhood maxima.

Per-ray suppression is strong but severe all-view occlusion accounts for 0% of sampled error at 3k and 1.32% on Newcap V1 at 12k. Zero-support pixels in 16 views account for 22.69% there, a broader association worth investigating. Estimated surfaces can be wrong or missing. The opacity filter excludes holes. Different fits and accepted pixels preclude longitudinal claims. No Phase Two run.
