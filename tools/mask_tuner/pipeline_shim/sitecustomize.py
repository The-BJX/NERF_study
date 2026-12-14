"""Bridges the tuner's advanced knobs into ``realcap.build_dataset``.

``build_dataset.py`` exposes ``--thresh``, ``--margin``, ``--res``, ``--views``
and ``--bg-color``, but calls ``soft_matte``/``refine_mask`` with *defaults* for
``lo``, ``hi``, ``band``, ``close``, ``max_hole_frac`` and ``min_area_frac``, and
derives ``a_plate`` from ``label_extent``.  Those are exactly the knobs the
tuner exposes, so the rebuild button runs

    python -m realcap.build_dataset ...            (cwd = nerf_lab)

with this directory on ``PYTHONPATH`` and the knobs in ``MASKTUNER_RECIPE``.
Python imports ``sitecustomize`` automatically at startup; we then patch the
function defaults in the already-imported ``realcap.calib`` module object, which
``build_dataset`` imports from a moment later.  No pipeline file is edited.

If ``MASKTUNER_RECIPE`` is unset this module is a no-op, so having it on
``PYTHONPATH`` is harmless.
"""

import json
import os

try:
    _recipe = os.environ.get("MASKTUNER_RECIPE")
    if _recipe:
        from realcap import calib

        r = json.loads(_recipe)
        # signature: refine_mask(diff, thresh, close, max_hole_frac, min_area_frac)
        calib.refine_mask.__defaults__ = (
            float(r["thresh"]), int(r["close"]),
            float(r["max_hole_frac"]), float(r["min_area_frac"]))
        # signature: soft_matte(frame, bg, plate=None, lo=8, hi=30,
        #                       bg_color=(1,1,1), thresh=14, band=3)
        calib.soft_matte.__defaults__ = (
            None, float(r["lo"]), float(r["hi"]), (1.0, 1.0, 1.0),
            float(r["thresh"]), int(r["band"]))

        _label_extent, _scale = calib.label_extent, float(r["a_plate_scale"])

        def label_extent(frame_bgr, C, min_area=150, _f=_label_extent, _s=_scale):
            v = _f(frame_bgr, C, min_area)
            return None if v is None else v * _s

        calib.label_extent = label_extent
        print("[mask_tuner] patched matting defaults: " + json.dumps(r, sort_keys=True),
              flush=True)
except Exception as exc:  # never break the pipeline
    print(f"[mask_tuner] WARNING: advanced knobs not applied: {exc!r}", flush=True)
