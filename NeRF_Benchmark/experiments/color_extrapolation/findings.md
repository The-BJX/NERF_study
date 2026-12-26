# Prespecified interpretation

No observations yet. The working hypothesis is falsifiable.

1. For identical test cameras compare signed per-frame changes in foreground
   PSNR and LPIPS against A. Keep all failed interventions. Improvement under
   fixed weights supports a correctable appearance contribution. A change
   without improvement indicates directional dependence only.
2. Contrast restricted and standard training on common held-out camera IDs.
   Report angle bins, counts and the separate training-count confound.
3. Report opacity leakage, silhouette IoU, distance spread and gray panels
   alongside color. A foggy gray view implicates accumulated opacity. A clean
   gray view does not establish accurate surfaces.
4. Compare near-surface RGB sensitivity and counterfactual sigma sensitivity
   separately. A steep angular derivative can reflect legitimate highlights.
   Do not infer material labels automatically.
5. Compare fresh base, constant, azimuth and angular models on identical splits.
   A change in leakage or IoU indicates training coupling. Report RGB costs too.
6. No intervention is an oracle for hidden surfaces or correct geometry.
   A null result rejects the usefulness of these corrections under the tested
   settings. It does not rule out all appearance errors. Do not attribute
   a percentage of total error to geometry or missing observations.
