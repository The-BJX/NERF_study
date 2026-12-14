#!/bin/bash
cd /root/nerf_lab || exit 1
for c in white_aloss sky_aloss sky_prior_aloss; do
  printf '%s: ' "$c"
  grep -E '\[final\]' "/tmp/a_$c.log" | tail -1
done
echo "--- background numbers:"
grep -E '^\[bg\]' /tmp/alpha.log
