# Occlusion Phase Two
Completed 54 fits and 5,598 test renders. Six existing H1 references. From NeRF_Benchmark in PowerShell

    $p="environments/core/Scripts/python.exe"
    $r="experiments/color_extrapolation"
    & $p "$r/scripts/occ_train.py" newcap_v1 newcap_v2 lego_high
    & $p "$r/scripts/occ_geo.py"
    & $p "$r/scripts/occ_matched.py"
    & $p "$r/scripts/occ_plot.py"

Finished jobs skip automatically. Use a fresh output root and image tag for independent reruns. Each result includes IDs, history, seed and training script digest. Same seed 206 for respective H1 schedules, one fit per condition. 128 px width. All changes training-only at steps 1000–1049, 1500–1549, 2000–2049 (multiply starts and durations by four at 12k). Mask loss always uses unmodified opacity on chosen samples. No extra inference changes.

- atten halves density on final RGB integration. auxiliary adds this RGB loss weighted 0.05.
- color, density, both rescale respective sample gradients by min(10,1/sqrt(T+1e-8)).
- selective scales excess density gain by 1 minus max weight and fraction of three other training cameras supporting a hidden candidate by mask, opacity and depth. Limited to T<0.5 within 2% diameter of candidate.
- dropout weakens density by 75% within 2% diameter of peak on 10% of rays. Ray-local, no spatially shared dropout mask.
- explore mixes 30% uniform interval probability into fine sampling, about 10% of total samples. explore_density adds density scaling.

comparison.csv uses fractions for agreement and coverage. For each test camera choose nearest angular separation to 5 and 15 degrees. Project opacity-normalized expected range from ground-truth foreground pixels into second test camera by containing pixel. Require opacity above 0.9 both sides, in-frame foreground target and range discrepancy below 2% bounding box diagonal (agreement1 uses 1%). Mean over views. Invalid pixels fail agreement. Occlusions and mask errors can count as disagreement. paired.csv gives changes in percentage points, normalized MAE change in percent of diagonal. matched.csv restricts to common valid source pixels. These are model consistency proxies without true depth. No Phase One peak-depth or training-view support equivalence.

No robust winner. Newcap V1 attenuation at 3k improves common-valid agreement at 15 degrees by 0.175 pp but loses 0.037 dB foreground and reverses at 12k. Lego dropout 12k gains 0.428 pp, shrinking to 0.072 pp matched. Single seed and many comparisons limit conclusions. Keep H1 as default.
