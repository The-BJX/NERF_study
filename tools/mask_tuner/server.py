"""Local web UI for tuning the turntable matting parameters of ``realcap``.

    python tools/mask_tuner/server.py --port 8765
    -> http://127.0.0.1:8765/

The pipeline itself (``nerf_lab/realcap/calib.py``) is used read-only: the app
imports ``refine_mask`` / ``trimap_alpha`` and replays the ~8 lines of
``soft_matte`` so that ``close``, ``max_hole_frac``, ``min_area_frac`` and
``band`` (which ``soft_matte`` hard-codes to defaults) can be varied.

Preview cost is kept low by caching, per capture, a 576x576 crop of up to 120
subsampled frames plus the median background; all matting then runs on that
crop instead of the full 720x1280 frame, so the morphology kernels keep their
*pixel* meaning.  Only the display is downscaled (576 -> 512).

Endpoints
---------
GET  /                     the page
GET  /api/meta             capture list, parameter schema, defaults (no decoding)
GET  /api/capture          decode + median-background a capture (cached); frame list
GET  /api/preview          rendered 3-panel image (JPEG, or PNG with format=png)
POST /api/rebuild          start ``python -m realcap.build_dataset ...`` (409 if busy)
GET  /api/rebuild          job state + log tail
POST /api/rebuild/cancel   terminate the running build

Only the standard library, numpy and opencv are used.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

sys.dont_write_bytecode = True  # importing the pipeline must not write .pyc there

import cv2
import numpy as np

try:  # Windows consoles default to cp936/cp1252; logs may contain any path
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(os.path.dirname(HERE))
NERF_LAB = os.path.join(WORKSPACE, "nerf_lab")
DATA_DIR = os.path.join(WORKSPACE, "true_world_data")
OUT_DIR = os.path.join(HERE, "out")
SHIM_DIR = os.path.join(HERE, "pipeline_shim")

sys.path.insert(0, NERF_LAB)
from realcap import calib  # noqa: E402  (read-only use of the pipeline)

PANEL = 512        # displayed panel size
CROP = 576         # working crop, 1:1 with source pixels
MAX_FRAMES = 120   # decoded frames kept in memory per capture
JPEG_QUALITY = 88
PIPELINE_DEFAULT_BG = 1.0

# Geometry from nerf_lab/data/real_pos{1,2}/meta.json (calib block).  pos2 is a
# different tripod position, so it needs its own ellipse; obj2_pos1 shares pos1.
_GEO_POS1 = dict(C=(333.6868, 785.5509), a=136.1017, b=57.4702, a_plate=197.1388)
_GEO_POS2 = dict(C=(361.8311, 733.0788), a=159.0904, b=61.7904, a_plate=226.8395)
CAPTURES = {
    "obj1_pos1": dict(label="obj1 pos1 - white hair", video="obj1_pos1.mp4",
                      blank="blank_pos1.mp4", **_GEO_POS1),
    "obj1_pos2": dict(label="obj1 pos2 - white hair", video="obj1_pos2.mp4",
                      blank="blank_pos2.mp4", **_GEO_POS2),
    "obj2_pos1": dict(label="obj2 pos1 - orange hair", video="obj2_pos1.mp4",
                      blank="blank_pos1.mp4", **_GEO_POS1),
}

# Single source of truth for the sliders: the page is built from /api/meta.
PARAMS = [
    dict(key="thresh", label="thresh tau", min=0, max=60, step=1, default=20,
         help="|I-bg| per-pixel threshold that seeds the foreground mask."),
    dict(key="close", label="close kernel", min=3, max=41, step=2, default=21, odd=True,
         help="Morphological closing kernel (px). Odd, so the kernel has a real "
              "centre pixel and stays symmetric about it."),
    dict(key="max_hole_frac", label="max hole frac", min=0, max=0.5, step=0.005, default=0.12,
         help="Fill enclosed holes smaller than this fraction of the object area. "
              "This is what saves white hair against a white wall."),
    dict(key="min_area_frac", label="min area frac", min=0, max=0.5, step=0.005, default=0.04,
         help="Drop connected components smaller than this fraction of the largest one."),
    dict(key="band", label="trimap band", min=0, max=10, step=1, default=3, integer=True,
         help="Width (px) of the soft alpha band that replaces the hard mask edge."),
    dict(key="lo", label="alpha lo", min=0, max=30, step=0.5, default=8,
         help="Inside the band: |I-bg| <= lo gives alpha 0."),
    dict(key="hi", label="alpha hi", min=0, max=60, step=0.5, default=30,
         help="Inside the band: |I-bg| >= hi gives alpha 1. Must be > lo."),
    dict(key="a_plate_scale", label="a_plate scale", min=0.8, max=1.6, step=0.01, default=1.0,
         help="Scales the plate ellipse (a_plate, b_plate, shift together). "
              ">1 keeps the rim and its contact shadow."),
    dict(key="bg_color", label="bg grey 0-1", min=0, max=1, step=0.01, default=0.5,
         help=f"Grey level of the composite background (pipeline default {PIPELINE_DEFAULT_BG})."),
]
PARAM_BY_KEY = {p["key"]: p for p in PARAMS}


class BadParam(Exception):
    def __init__(self, key, msg):
        super().__init__(f"{key}: {msg}")
        self.key, self.msg = key, msg


def parse_params(qs):
    """Validate every matting parameter; raise BadParam (-> HTTP 400) on garbage."""
    p = {}
    for spec in PARAMS:
        raw = (qs.get(spec["key"]) or [""])[0]
        if raw == "":
            v = float(spec["default"])
        else:
            try:
                v = float(raw)
            except ValueError:
                raise BadParam(spec["key"], f"not a number: {raw!r}")
            if not np.isfinite(v):
                raise BadParam(spec["key"], "must be finite")
        if v < spec["min"] or v > spec["max"]:
            raise BadParam(spec["key"], f"{v:g} outside [{spec['min']}, {spec['max']}]")
        if spec.get("odd"):
            iv = int(round(v))
            if abs(v - iv) > 1e-9:
                raise BadParam(spec["key"], f"must be an integer, got {v:g}")
            if iv % 2 == 0:
                raise BadParam(spec["key"], f"must be odd, got {iv} (a symmetric "
                                            "kernel needs a centre pixel)")
            v = iv
        elif spec.get("integer"):
            iv = int(round(v))
            if abs(v - iv) > 1e-9:
                raise BadParam(spec["key"], f"must be an integer, got {v:g}")
            v = iv
        p[spec["key"]] = float(v)
    if p["hi"] <= p["lo"]:
        raise BadParam("hi", f"{p['hi']:g} must be greater than lo={p['lo']:g} "
                             "(otherwise alpha band has zero width)")
    return p


# --------------------------------------------------------------------- capture
class Capture:
    """Decoded crop + median background for one video pair (built once)."""

    def __init__(self, cid):
        spec = CAPTURES[cid]
        self.cid = cid
        self.spec = spec
        self.label = spec["label"]
        self.video = os.path.join(DATA_DIR, spec["video"])
        self.blank = os.path.join(DATA_DIR, spec["blank"])
        self.frames = []          # source frame indices held in memory
        self.crops = None         # (N, CROP, CROP, 3) uint8
        self.bg = None            # (CROP, CROP, 3) uint8
        self.box = (0, 0)         # crop top-left in the source frame
        self.fps = 30.0
        self.frame_count = 0
        self.load_ms = 0.0
        self.plate_cache = collections.OrderedDict()

    # -- geometry ---------------------------------------------------------
    def plate(self, scale):
        """Turntable disc mask, cached per scale.  Mirrors build_dataset."""
        key = round(float(scale), 3)
        hit = self.plate_cache.get(key)
        if hit is not None:
            self.plate_cache.move_to_end(key)
            return hit
        a = self.spec["a_plate"] * scale
        b = a * (self.spec["b"] / self.spec["a"])
        shift = 0.30 * self.spec["a"]          # also covers the disc's side wall
        m = np.zeros((CROP, CROP), np.uint8)
        cx, cy = self.c2
        for dy in (0.0, shift):
            cv2.ellipse(m, (int(round(cx)), int(round(cy + dy))),
                        (int(round(a)), int(round(b))), 0, 0, 360, 255, -1)
        m = cv2.dilate(m, np.ones((7, 7), np.uint8)) > 127   # pad=3
        self.plate_cache[key] = m
        if len(self.plate_cache) > 8:
            self.plate_cache.popitem(last=False)
        return m

    # -- decoding ---------------------------------------------------------
    def load(self):
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.video}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not w or not h:
            ok, first = cap.read()
            if not ok:
                raise RuntimeError(f"cannot read first frame: {self.video}")
            h, w = first.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        side = min(CROP, w, h)
        x0 = int(np.clip(round(self.spec["C"][0] - side / 2), 0, w - side))
        # plate centre sits 2/3 down the crop so the figurine fits above it
        y0 = int(np.clip(round(self.spec["C"][1] - 0.67 * side), 0, h - side))
        self.box = (x0, y0)
        self.c2 = (self.spec["C"][0] - x0, self.spec["C"][1] - y0)

        n = self.frame_count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_FRAMES
        step = max(1, int(np.ceil(n / MAX_FRAMES)))
        self.crops = np.empty((MAX_FRAMES, side, side, 3), np.uint8)
        i = kept = 0
        while kept < MAX_FRAMES:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                self.crops[kept] = f[y0:y0 + side, x0:x0 + side]
                self.frames.append(i)
                kept += 1
            i += 1
        cap.release()
        self.crops = self.crops[:kept]
        self.frame_count = max(self.frame_count, i)
        self.step = step
        self._load_background(side)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[capture] {self.cid}: {kept} frames (every {step}), "
              f"crop {side}x{side} at {self.box}, bg {self.load_ms:.0f} ms", flush=True)

    def _load_background(self, side):
        """Per-pixel median of the blank video, at crop resolution (memory-light)."""
        cap = cv2.VideoCapture(self.blank)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open blank video: {self.blank}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 240
        every = max(1, total // 12)
        x0, y0 = self.box
        fs, i = [], 0
        while len(fs) < 12:
            ok, f = cap.read()
            if not ok:
                break
            if i % every == 0:
                fs.append(f[y0:y0 + side, x0:x0 + side].copy())
            i += 1
        cap.release()
        if not fs:
            raise RuntimeError(f"cannot read blank video: {self.blank}")
        self.bg = np.median(np.stack(fs).astype(np.float32), 0).astype(np.uint8)
        self.bg_f = self.bg.astype(np.int16)


_captures = {}
_captures_lock = threading.Lock()
_render_lock = threading.Lock()


def get_capture(cid):
    if cid not in CAPTURES:
        raise KeyError(f"unknown capture {cid!r}; have {sorted(CAPTURES)}")
    with _captures_lock:
        rec = _captures.get(cid)
        if rec is None:
            rec = Capture(cid)
            rec.load()
            _captures[cid] = rec
        return rec


# ---------------------------------------------------------------------- render
def render(rec, slot, p):
    """Original | mask overlay | composite, side by side at PANEL px each."""
    t0 = time.perf_counter()
    frame = rec.crops[slot]
    d = np.abs(frame.astype(np.int16) - rec.bg_f).max(2).astype(np.float32)

    mask = calib.refine_mask(d, thresh=p["thresh"], close=int(p["close"]),
                             max_hole_frac=p["max_hole_frac"],
                             min_area_frac=p["min_area_frac"])
    plate = rec.plate(p["a_plate_scale"])
    alpha_mask = mask | plate

    # same recipe as calib.soft_matte (which cannot take close/hole params):
    # soft alpha only in a thin band, hard 1 inside, so no dark fringe + no speckle
    a_soft = np.clip((d - p["lo"]) / (p["hi"] - p["lo"]), 0.0, 1.0)
    alpha = calib.trimap_alpha(alpha_mask, band=int(p["band"]), alpha_soft=a_soft)
    alpha = cv2.medianBlur((alpha * 255).astype(np.uint8), 3).astype(np.float32) / 255.0

    bg = np.float32(p["bg_color"] * 255.0)
    comp = (alpha[..., None] * frame.astype(np.float32)
            + (1.0 - alpha[..., None]) * bg).astype(np.uint8)

    # overlay: red = object only, green = plate only, yellow = both.  Both is the
    # common case on the glossy disc (the rotating label/reflections differ from
    # the blank median), and it is what the final alpha actually keeps.
    ov = frame.copy()
    for sel, bgr in ((mask & ~plate, (40, 40, 230)),
                     (plate & ~mask, (60, 210, 60)),
                     (mask & plate, (40, 200, 230))):
        ov[sel] = (0.35 * ov[sel] + 0.65 * np.float32(bgr)).astype(np.uint8)

    panels = [cv2.resize(im, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
              for im in (frame, ov, comp)]
    titles = [f"{rec.label}  |  source frame {rec.frames[slot]}",
              "mask overlay   red=object  green=plate  yellow=both",
              f"composite   bg grey={p['bg_color']:.2f}"]
    bar = np.zeros((26, PANEL, 3), np.uint8)
    canvas = np.full((PANEL + 26, PANEL * 3 + 4, 3), 18, np.uint8)
    x = 0
    for im, title in zip(panels, titles):
        canvas[26:, x:x + PANEL] = im
        tile = bar.copy()
        cv2.putText(tile, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (235, 235, 235), 1, cv2.LINE_AA)
        canvas[:26, x:x + PANEL] = tile
        x += PANEL + 2

    info = dict(render_ms=(time.perf_counter() - t0) * 1000.0,
                mask_frac=float(alpha_mask.mean()), alpha_mean=float(alpha.mean()),
                plate_frac=float(plate.mean()), frame=rec.frames[slot])
    return canvas, info


# ----------------------------------------------------------------------- build
class BuildJob:
    """One build_dataset subprocess at a time, with a ring-buffer log tail."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.running = False
        self.returncode = None
        self.cmd = []
        self.env_note = ""
        self.out = ""
        self.started = 0.0
        self.finished = 0.0
        self.lines = collections.deque(maxlen=400)

    def start(self, capture_id, p, views, res, margin, bg):
        with self.lock:
            if self.running:
                return False, "a rebuild is already running"
            out = os.path.join(OUT_DIR, capture_id)
            # a previous build with more views would leave stale view_XXXX.png
            # behind, so start from a clean directory (never outside OUT_DIR)
            if os.path.isdir(out) and os.path.commonpath(
                    [os.path.abspath(out), OUT_DIR]) == OUT_DIR:
                try:
                    shutil.rmtree(out)
                except OSError as exc:   # e.g. a viewer holding a PNG open
                    print(f"[build] could not clear {out}: {exc}", flush=True)
            spec = CAPTURES[capture_id]
            cmd = [sys.executable, "-m", "realcap.build_dataset",
                   "--video", os.path.join(DATA_DIR, spec["video"]),
                   "--blank", os.path.join(DATA_DIR, spec["blank"]),
                   "--out", out,
                   "--views", str(views), "--res", str(res),
                   "--thresh", f"{p['thresh']:g}", "--margin", f"{margin:g}",
                   "--bg-color", f"{p['bg_color']:g}", f"{p['bg_color']:g}",
                   f"{p['bg_color']:g}"]
            env = os.environ.copy()
            # build_dataset has no CLI flags for close/band/lo/hi/a_plate_scale;
            # the shim patches those defaults at interpreter start (see
            # pipeline_shim/sitecustomize.py) so the sliders really take effect.
            env["PYTHONPATH"] = SHIM_DIR + os.pathsep + NERF_LAB
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["MASKTUNER_RECIPE"] = json.dumps({
                "thresh": p["thresh"], "close": int(p["close"]),
                "max_hole_frac": p["max_hole_frac"],
                "min_area_frac": p["min_area_frac"], "band": int(p["band"]),
                "lo": p["lo"], "hi": p["hi"],
                "a_plate_scale": p["a_plate_scale"]})
            self.lines.clear()
            self.lines.append("$ " + " ".join(cmd))
            self.lines.append(f"  (cwd={NERF_LAB}; advanced matting knobs via "
                              f"MASKTUNER_RECIPE, pipeline files untouched)")
            self.cmd, self.out = cmd, out
            self.started, self.finished = time.time(), 0.0
            self.returncode, self.running = None, True
            try:
                self.proc = subprocess.Popen(
                    cmd, cwd=NERF_LAB, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1)
            except OSError as exc:
                self.running = False
                self.returncode = -1
                self.lines.append(f"[spawn failed] {exc}")
                return False, f"could not start python: {exc}"
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
            return True, out

    def _pump(self, proc):
        for line in proc.stdout:
            with self.lock:
                self.lines.append(line.rstrip("\r\n"))
        rc = proc.wait()
        with self.lock:
            self.returncode = rc
            self.running = False
            self.finished = time.time()
            self.lines.append(f"[exit {rc}] {'ok' if rc == 0 else 'FAILED'}  "
                              f"out={self.out}")

    def cancel(self):
        with self.lock:
            if not self.running or self.proc is None:
                return False
            self.proc.terminate()
            return True

    def snapshot(self):
        with self.lock:
            return dict(running=self.running, returncode=self.returncode,
                        cmd=self.cmd, out=self.out,
                        elapsed=(time.time() - self.started) if self.started else 0.0,
                        lines=list(self.lines))


JOB = BuildJob()


# ------------------------------------------------------------------------ http
def _meta():
    return dict(
        workspace=WORKSPACE, python=sys.executable,
        pipeline=dict(calib=os.path.join(NERF_LAB, "realcap", "calib.py")),
        preview=dict(panel=PANEL, crop=CROP, max_frames=MAX_FRAMES),
        captures=[dict(id=k, label=v["label"], video=v["video"],
                       blank=v["blank"], frame_count_hint=None)
                  for k, v in CAPTURES.items()],
        params=PARAMS, out_dir=OUT_DIR,
        pipeline_default_bg=PIPELINE_DEFAULT_BG,
    )


class Handler(BaseHTTPRequestHandler):
    server_version = "maskTuner/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing ---------------------------------------------------------
    def log_message(self, fmt, *args):
        return  # we log our own one-liners

    def _send(self, status, body, ctype, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)
        ms = (time.perf_counter() - self._t0) * 1000
        print(f"{self.command} {self.path[:110]} -> {status} {len(body)}B {ms:.0f}ms",
              flush=True)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _err(self, status, msg, **kw):
        self._json(status, dict(error=msg, **kw))

    def _drain(self):
        """Consume an unread request body so keep-alive framing stays valid."""
        n = int(self.headers.get("Content-Length") or 0)
        if n > 0:
            self.rfile.read(n)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise BadParam("body", f"invalid JSON: {exc}")

    # -- dispatch ---------------------------------------------------------
    def do_GET(self):
        self._t0 = time.perf_counter()
        path = urlsplit(self.path).path
        qs = parse_qs(urlsplit(self.path).query)
        try:
            if path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as fh:
                    body = fh.read()
                return self._send(200, body, "text/html; charset=utf-8")
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if path == "/api/meta":
                return self._json(200, _meta())
            if path == "/api/capture":
                return self._capture(qs)
            if path == "/api/preview":
                return self._preview(qs)
            if path == "/api/rebuild":
                return self._json(200, JOB.snapshot())
            return self._err(404, f"no such path: {path}")
        except BadParam as exc:
            self._err(400, exc.msg, field=exc.key)
        except KeyError as exc:
            self._err(404, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._err(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        self._t0 = time.perf_counter()
        path = urlsplit(self.path).path
        try:
            if path != "/api/rebuild":
                self._drain()   # /api/rebuild reads its own JSON body
            if path == "/api/rebuild":
                return self._start_build()
            if path == "/api/rebuild/cancel":
                return self._json(200, dict(cancelled=JOB.cancel(), **JOB.snapshot()))
            return self._err(404, f"no such path: {path}")
        except BadParam as exc:
            self._err(400, exc.msg, field=exc.key)
        except KeyError as exc:
            self._err(404, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._err(500, f"{type(exc).__name__}: {exc}")

    # -- handlers ---------------------------------------------------------
    def _capture(self, qs):
        cid = (qs.get("capture") or ["obj1_pos1"])[0]
        rec = get_capture(cid)
        return self._json(200, dict(
            id=cid, label=rec.label, frames=rec.frames,
            frame_count=rec.frame_count, fps=rec.fps, step=rec.step,
            crop=dict(side=int(rec.crops.shape[1]), x=rec.box[0], y=rec.box[1]),
            load_ms=round(rec.load_ms, 1), video=rec.video, blank=rec.blank))

    def _preview(self, qs):
        cid = (qs.get("capture") or ["obj1_pos1"])[0]
        p = parse_params(qs)
        raw_frame = (qs.get("frame") or [""])[0]
        rec = get_capture(cid)
        if raw_frame in ("", None):
            slot = len(rec.frames) // 2
        else:
            try:
                want = int(float(raw_frame))
            except ValueError:
                raise BadParam("frame", f"not an index: {raw_frame!r}")
            if want < 0 or want >= rec.frame_count:
                raise BadParam("frame", f"{want} outside [0, {rec.frame_count - 1}]")
            frames = np.asarray(rec.frames)
            slot = int(np.abs(frames - want).argmin())
        if slot < 0 or slot >= len(rec.frames):
            raise BadParam("frame", f"no cached frame for {raw_frame!r}")
        with _render_lock:
            img, info = render(rec, slot, p)
        fmt = (qs.get("format") or ["jpeg"])[0].lower()
        ext = ".png" if fmt in ("png", "image/png") else ".jpg"
        ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                               if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError(f"encode failed ({ext})")
        self._send(200, buf.tobytes(),
                   "image/png" if ext == ".png" else "image/jpeg",
                   dict(**{"X-Render-Ms": f"{info['render_ms']:.1f}",
                           "X-Source-Frame": info["frame"],
                           "X-Capture": cid,
                           "X-Mask-Frac": f"{info['mask_frac']:.4f}",
                           "X-Alpha-Mean": f"{info['alpha_mean']:.4f}"}))

    def _start_build(self):
        body = self._body()
        cid = body.get("capture") or "obj1_pos1"
        if cid not in CAPTURES:
            raise BadParam("capture", f"unknown capture {cid!r}")
        # validate through the same schema as the preview
        qs = {k: [str(body[k])] for k in PARAM_BY_KEY if k in body}
        p = parse_params(qs)
        views = _int_field(body, "views", 1, 2000, 140)
        res = _int_field(body, "res", 64, 1024, 512)
        margin = _float_field(body, "margin", 1.0, 2.0, 1.12)
        ok, note = JOB.start(cid, p, views, res, margin, p["bg_color"])
        payload = JOB.snapshot()
        if not ok:
            payload["error"] = note
            return self._json(409, payload)
        payload["started"] = True
        return self._json(202, payload)


def _int_field(body, key, lo, hi, default):
    v = body.get(key, default)
    try:
        iv = int(round(float(v)))
    except (TypeError, ValueError):
        raise BadParam(key, f"not a number: {v!r}")
    if iv < lo or iv > hi:
        raise BadParam(key, f"{iv} outside [{lo}, {hi}]")
    return iv


def _float_field(body, key, lo, hi, default):
    v = body.get(key, default)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        raise BadParam(key, f"not a number: {v!r}")
    if not np.isfinite(fv) or fv < lo or fv > hi:
        raise BadParam(key, f"{fv:g} outside [{lo}, {hi}]")
    return fv


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--preload", default="", help="capture id to decode at startup")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.preload:
        try:
            get_capture(args.preload)
        except Exception as exc:
            print(f"[preload] {args.preload}: {exc}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"mask tuner  ->  http://{args.host}:{args.port}/", flush=True)
    print(f"workspace   =  {WORKSPACE}", flush=True)
    print(f"data        =  {DATA_DIR}", flush=True)
    print(f"builds write=  {OUT_DIR}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
