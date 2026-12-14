# mask tuner

A small local web UI for tuning the background-removal / matting parameters of
the turntable capture pipeline in `nerf_lab/realcap/` (`calib.py` +
`build_dataset.py`).  It renders one frame of a capture as a live 3-panel
preview - **original | mask overlay | composite** - and can rebuild the dataset
with the tuned parameters.

Standard library + `numpy` + `opencv-python-headless` only.  The pipeline files
are imported read-only; nothing outside this folder is modified.

## Start

From the repository root (`C:\codes\NERF_study`):

```
python tools/mask_tuner/server.py --port 8765
```

Open **http://127.0.0.1:8765/** (the server prints the URL; `--host` changes the
bind address, `--preload obj1_pos1` decodes a capture at startup).

The first request for a capture decodes it (~3 s): frames are subsampled to at
most 120 (103 of 721 for pos1, 114 of 684 for pos2, 115 of 690 for obj2) and
cropped to 576x576 around the plate, and the blank video is median-reduced to a
static background at the same crop.  Both stay in memory, so frame scrubbing and
parameter changes are ~40 ms per render.

## The three panels

1. **original** - the selected source frame (576 px crop, 1:1 with the frame).
2. **mask overlay** - red = object mask from `refine_mask`, green = turntable
   disc (`ellipse_mask`), yellow = both (the disc's glossy top and the rotating
   label differ from the blank median, so the foreground often covers it too).
   The final alpha keeps the union, so the plate is always included.
3. **composite** - `alpha * frame + (1 - alpha) * bg_color`, the same compositing
   as `calib.soft_matte`.

The crop is 1:1 with the source pixels on purpose: kernel sizes such as `close`
stay in real pixels instead of changing meaning with a preview downscale.  Only
the display is resized (576 -> 512 px per panel).

## Parameters

| control | pipeline symbol | meaning |
|---|---|---|
| `thresh` (0-60) | `thresh` / `tau` | `max over channels of abs(frame - bg) > tau` seeds the foreground mask.  Too high eats shadowed edges, too low keeps noise. |
| `close` (3-41, odd) | `close` | morphological closing kernel in px, applied twice in `refine_mask`.  Odd so the kernel has a centre pixel and is symmetric about it.  Bridges seams in the silhouette; too large welds the object to specks. |
| `max_hole_frac` (0-0.5) | `max_hole_frac` | enclosed holes smaller than this fraction of the object area are filled.  This is what recovers white hair against the white wall. |
| `min_area_frac` (0-0.5) | `min_area_frac` | connected components smaller than this fraction of the largest one are dropped (sensor specks, the cable loop). |
| `band` (0-10) | `band` | width in px of the trimap band: alpha is forced to 1 inside the eroded mask and 0 outside the dilated mask, and only the band is soft.  Avoids both the dark fringe of a hard mask and the speckle of a fully soft matte. |
| `lo`, `hi` (`hi > lo`) | `lo`, `hi` | inside the band, alpha = clip((diff - lo) / (hi - lo)), where diff is the same per-pixel difference. |
| `a_plate_scale` (0.8-1.6) | `a_plate` | scales the plate ellipse (a, b and the 0.30*a shift together).  >1 keeps the rim and its contact shadow, <1 trims an over-large ellipse. |
| `bg_color` (0-1) | `bg_color` | grey level of the composited background (the pipeline default is 1.0 = white; the tuner starts at 0.5 so light edges are visible). |
| frame slider | - | source frame index; snaps to the nearest subsampled frame.  Left/Right arrows also scrub. |

Changing anything re-renders through `/api/preview` (debounced, ~40 ms render,
~50 ms round trip at 512 px panels).

## Rebuild dataset

The button runs, from `C:\codes\NERF_study\nerf_lab` (paths are absolute, so it
works with the repository in a Chinese-named directory too):

```
python -m realcap.build_dataset ^
    --video C:\codes\NERF_study\true_world_data\obj1_pos1.mp4 ^
    --blank C:\codes\NERF_study\true_world_data\blank_pos1.mp4 ^
    --out   C:\codes\NERF_study\tools\mask_tuner\out\obj1_pos1 ^
    --views 140 --res 512 --thresh 20 --margin 1.12 --bg-color 0.5 0.5 0.5
```

`build_dataset.py` has no CLI flags for `close`, `max_hole_frac`,
`min_area_frac`, `band`, `lo`, `hi` or `a_plate`, so the tuner passes them in
`MASKTUNER_RECIPE` and puts `pipeline_shim/` on `PYTHONPATH`.  Python imports
`sitecustomize` at startup; that shim patches the *defaults* of
`calib.soft_matte` / `calib.refine_mask` and scales `calib.label_extent`
(`a_plate`) in the already-imported module.  The pipeline modules themselves are
never edited, and with `MASKTUNER_RECIPE` unset the shim is a no-op.

The log tail is shown in the page (last 400 lines, auto-scrolled).  Output goes
to `out/<capture>/` inside this folder, which is emptied first so a build with
fewer views cannot leave stale `view_XXXX.png` behind.  Only one build can run
at a time: the button is disabled while it runs and a second
`POST /api/rebuild` gets `409`; `cancel` terminates it.

## Endpoints

| endpoint | description |
|---|---|
| `GET /` | the single-page UI (`index.html`). |
| `GET /api/meta` | capture list, parameter schema (min/max/step/default/help), defaults, output dir.  No video decoding. |
| `GET /api/capture?capture=obj1_pos1` | decodes the capture (once, cached) and returns `frames`, `frame_count`, `fps`, `step`, crop box, `load_ms`. |
| `GET /api/preview?capture=&frame=&thresh=&close=&max_hole_frac=&min_area_frac=&band=&lo=&hi=&a_plate_scale=&bg_color=&format=jpeg\|png` | the 3-panel image (`image/jpeg`, or `image/png` with `format=png`).  Headers: `X-Render-Ms`, `X-Source-Frame`, `X-Mask-Frac`, `X-Alpha-Mean`. |
| `POST /api/rebuild` | starts the build; JSON body = the matting parameters plus `views`, `res`, `margin`.  `202` started, `409` already running, `400` bad parameter. |
| `GET /api/rebuild` | `{running, returncode, cmd, out, elapsed, lines}` for the log tail. |
| `POST /api/rebuild/cancel` | terminates the running build. |

Invalid parameters return `400` with `{"error": "...", "field": "..."}` -
for example `close=4` is rejected because the kernel must be odd, `hi <= lo`
because the alpha band would have zero width, or a frame index outside the
video.  Boundary values (close=3/41, band=0/10, thresh=0/60, bg=0/1) all work.

## Files

```
server.py                    http.server app (preview + rebuild endpoints)
index.html                   single-page UI (no build step, no dependencies)
pipeline_shim/sitecustomize.py  forwards the advanced knobs into build_dataset
preview_example.png          example render saved from /api/preview
out/                         dataset builds (created on demand)
```

## Notes and limits

- Plate geometry is hard-coded from the produced
  `nerf_lab/data/real_pos{1,2}/meta.json` (`calib` block):
  pos1 `C=(333.7, 785.6) a=136.1 b=57.5 a_plate=197.1`,
  pos2 `C=(361.8, 733.1) a=159.1 b=61.8 a_plate=226.8`.
  `obj2_pos1` shares the pos1 rig.  If you re-calibrate, update `CAPTURES` in
  `server.py`.
- Memory: ~100-115 MB per decoded capture (up to 120 frames x 576x576x3).
  Captures are cached for the server's lifetime; restart to drop them.
- The crop box and plate centre come from the hard-coded calibration; changing
  `a_plate_scale` only regenerates the ellipse (`a`, `b` and the `0.30*a` shift),
  never the crop - exactly what `build_dataset.py` does with `ellipse_mask`.
- Everything binds to 127.0.0.1 and there is no authentication; it is a local
  tuning tool, not a service.
