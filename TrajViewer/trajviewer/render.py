"""Software 3D renderer for the trajectory viewport.

No OpenGL, no matplotlib: everything is drawn with Pillow into an RGB image
that Tkinter displays.  That keeps the tool installable on any Windows machine
with numpy + Pillow and makes the look fully controllable.

The scene is intentionally schematic: a 1 m grid, the camera path, and one
frustum per frame drawn with the real field of view of the video stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import math3d


# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
BG_TOP = (13, 16, 23)
BG_BOTTOM = (20, 25, 36)
PANEL = (20, 24, 33)
GRID = (33, 40, 54)
GRID_MAJOR = (46, 56, 75)
AXIS_X = (255, 107, 107)
AXIS_Y = (126, 231, 135)
AXIS_Z = (110, 168, 255)
TEXT = (230, 237, 243)
MUTED = (125, 137, 156)
ACCENT = (79, 214, 255)
WARN = (255, 180, 84)
BAD = (255, 110, 105)
GOOD = (126, 231, 135)
RAW_PATH = (255, 110, 105)
CORR_GHOST = (255, 180, 84)

# blue -> teal -> amber
_GRADIENT = np.array(
    [
        [0.36, 0.55, 1.00],
        [0.21, 0.82, 0.78],
        [0.55, 0.91, 0.55],
        [1.00, 0.82, 0.40],
    ]
)


def gradient(t: float) -> tuple[int, int, int]:
    t = float(min(max(t, 0.0), 1.0))
    pos = t * (len(_GRADIENT) - 1)
    i = min(int(pos), len(_GRADIENT) - 2)
    f = pos - i
    c = _GRADIENT[i] * (1.0 - f) + _GRADIENT[i + 1] * f
    return tuple(int(round(v * 255)) for v in c)


def fade(color, amount: float, bg=BG_BOTTOM):
    """Blend a colour toward the background (depth cue)."""
    amount = float(min(max(amount, 0.0), 1.0))
    return tuple(int(round(c * (1.0 - amount) + b * amount)) for c, b in zip(color, bg))


# --------------------------------------------------------------------------- #
# View state
# --------------------------------------------------------------------------- #
@dataclass
class View:
    yaw_deg: float = 35.0
    pitch_deg: float = 24.0
    distance: float = 4.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fov_deg: float = 42.0

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (eye, right, up, forward).

        ``yaw`` is the azimuth of the camera *position* around the target and
        ``pitch`` its elevation above the horizon, so a positive pitch puts the
        camera above the scene looking down.  ``forward`` points at the target.
        """
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(max(-88.0, min(88.0, self.pitch_deg)))
        offset = np.array(
            [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]
        )
        eye = self.target + offset * self.distance
        forward = -offset
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return eye, right, up, forward

    def orbit(self, dx_px: float, dy_px: float) -> None:
        self.yaw_deg -= dx_px * 0.32
        self.pitch_deg = max(-85.0, min(85.0, self.pitch_deg + dy_px * 0.28))

    def pan(self, dx_px: float, dy_px: float, height_px: int) -> None:
        _, right, up, _ = self.basis()
        scale = 2.0 * self.distance * math.tan(math.radians(self.fov_deg) * 0.5) / max(height_px, 1)
        self.target = self.target - right * (dx_px * scale) + up * (dy_px * scale)

    def zoom(self, factor: float) -> None:
        self.distance = max(0.05, min(4000.0, self.distance * factor))


def fit_view(points: np.ndarray, aspect: float = 1.5) -> View:
    """A pleasant starting camera: look at the path broadside, slightly above."""
    v = View()
    if points is None or len(points) == 0:
        return v
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    center = (lo + hi) * 0.5
    radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.3)
    v.target = center

    # Aim the view perpendicular to the dominant horizontal direction so the
    # path is seen broadside instead of edge-on.
    xy = points[:, :2] - center[:2]
    if len(xy) > 3 and float(np.linalg.norm(xy.std(axis=0))) > 1e-6:
        cov = np.cov(xy.T)
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, int(np.argmax(evals))]
        angle = math.degrees(math.atan2(major[1], major[0]))
        v.yaw_deg = angle - 90.0
    v.pitch_deg = 27.0

    half_fov_y = math.radians(v.fov_deg) * 0.5
    half_fov_x = math.atan(math.tan(half_fov_y) * max(aspect, 0.2))
    v.distance = radius / max(math.sin(min(half_fov_x, half_fov_y)), 1e-3) * 0.82
    return v


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
class Projector:
    def __init__(self, view: View, width: int, height: int, scale: float = 1.0):
        self.width = width
        self.height = height
        self.scale = scale
        self.w = width * scale
        self.h = height * scale
        self.eye, self.right, self.up, self.forward = view.basis()
        self.focal = (self.h * 0.5) / math.tan(math.radians(view.fov_deg) * 0.5)

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        rel = np.asarray(pts, dtype=np.float64) - self.eye
        return np.stack([rel @ self.right, rel @ self.up, rel @ self.forward], axis=-1)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cam = self.to_camera(pts)
        z = cam[:, 2]
        zz = np.maximum(z, 1e-6)
        sx = self.w * 0.5 + self.focal * cam[:, 0] / zz
        sy = self.h * 0.5 - self.focal * cam[:, 1] / zz
        return np.stack([sx, sy], axis=1), z, np.isfinite(sx) & np.isfinite(sy)

    def segment(self, a: np.ndarray, b: np.ndarray, near: float = 0.02):
        """Clip a world-space segment against the near plane and project it."""
        ca, cb = self.to_camera(np.stack([a, b]))
        za, zb = ca[2], cb[2]
        if za <= near and zb <= near:
            return None
        if za <= near:
            ca = ca + (cb - ca) * ((near - za) / (zb - za))
        elif zb <= near:
            cb = cb + (ca - cb) * ((near - zb) / (za - zb))
        p0 = (self.w * 0.5 + self.focal * ca[0] / ca[2], self.h * 0.5 - self.focal * ca[1] / ca[2])
        p1 = (self.w * 0.5 + self.focal * cb[0] / cb[2], self.h * 0.5 - self.focal * cb[1] / cb[2])
        return p0, p1


# --------------------------------------------------------------------------- #
# Scene model (world-space data prepared once per pose set)
# --------------------------------------------------------------------------- #
@dataclass
class SceneData:
    p: np.ndarray  # (N,3) camera centres
    R: np.ndarray  # (N,3,3)
    seconds: np.ndarray
    corners: np.ndarray  # (N,4,3) near-plane corners in world
    up_vec: np.ndarray  # (N,3) camera "up" in world
    path_length: np.ndarray  # (N,) cumulative arc length
    intr: dict
    frustum_idx: np.ndarray  # evenly spread over motion + rotation


def _effort_indices(p: np.ndarray, R: np.ndarray, budget: int) -> np.ndarray:
    """Pick frames spread evenly over 'how much the camera did'.

    Using arc length alone would pile every icon onto the stationary prologue;
    adding the rotation angle keeps a pan-in-place just as visible as a walk.
    """
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=int)
    budget = max(2, min(int(budget), n))
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    ang = np.array(
        [math.degrees(float(np.linalg.norm(math3d.rot_log(R[i + 1] @ R[i].T)))) for i in range(n - 1)]
    )
    span = max(float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))), 0.3)
    effort = np.concatenate([[0.0], step + ang * (span * 0.02)])
    cum = np.cumsum(effort)
    if cum[-1] <= 1e-9:
        return np.linspace(0, n - 1, budget).astype(int)
    targets = np.linspace(0.0, cum[-1], budget)
    idx = np.searchsorted(cum, targets)
    idx = np.clip(idx, 0, n - 1)
    idx = np.unique(idx)
    if idx[0] != 0:
        idx = np.concatenate([[0], idx])
    if idx[-1] != n - 1:
        idx = np.concatenate([idx, [n - 1]])
    return idx


def build_scene(poses, intr: dict, frustum_size: float, frustum_budget: int = 220) -> SceneData:
    rays = math3d.camera_frustum_rays(intr)
    size = frustum_size
    corners = []
    up_vec = []
    for i in range(len(poses)):
        R = poses.R[i]
        d = size
        c = np.array([poses.p[i] + R @ (ray * d) for ray in rays])
        corners.append(c)
        up_vec.append(-R[:, 1])
    corners = np.asarray(corners) if corners else np.zeros((0, 4, 3))
    up_vec = np.asarray(up_vec) if up_vec else np.zeros((0, 3))
    step = np.linalg.norm(np.diff(poses.p, axis=0), axis=1) if len(poses) > 1 else np.zeros(0)
    arc = np.concatenate([[0.0], np.cumsum(step)]) if len(poses) else np.zeros(0)
    return SceneData(
        p=poses.p,
        R=poses.R,
        seconds=poses.seconds,
        corners=corners,
        up_vec=up_vec,
        path_length=arc,
        intr=intr,
        frustum_idx=_effort_indices(poses.p, poses.R, frustum_budget),
    )


# --------------------------------------------------------------------------- #
# Draw options
# --------------------------------------------------------------------------- #
@dataclass
class DrawOptions:
    show_grid: bool = True
    show_frustums: bool = True
    show_raw: bool = True
    show_correction: bool = True
    show_ground_trace: bool = True
    show_axes: bool = True
    max_frustums: int = 220
    selected: int = -1
    hover: int = -1
    title: str = ""
    subtitle: str = ""


# --------------------------------------------------------------------------- #
# Renderer
# --------------------------------------------------------------------------- #
class Renderer:
    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)
        self._bg = self._make_background()
        self._font_cache: dict[int, ImageFont.FreeTypeFont] = {}
        self._path_cache_key = None
        self._path_cache = None

    # -- background ------------------------------------------------------
    def _make_background(self) -> Image.Image:
        h = self.height
        top = np.array(BG_TOP, dtype=np.float64)
        bottom = np.array(BG_BOTTOM, dtype=np.float64)
        t = np.linspace(0.0, 1.0, h)[:, None, None]
        rows = top[None, :] * (1 - t) + bottom[None, :] * t
        arr = np.repeat(rows, self.width, axis=1)
        # A soft vignette so the trajectory pops out of the corners.
        yy, xx = np.mgrid[0:h, 0:self.width]
        cx, cy = self.width * 0.5, h * 0.45
        r = np.sqrt(((xx - cx) / (self.width * 0.75)) ** 2 + ((yy - cy) / (h * 0.85)) ** 2)
        dark = np.clip((r - 0.55) / 0.85, 0.0, 1.0)[:, :, None] * 0.25
        arr = arr * (1.0 - dark)
        return Image.fromarray(arr.astype(np.uint8), "RGB")

    def resize(self, width: int, height: int) -> None:
        self.width = max(int(width), 2)
        self.height = max(int(height), 2)
        self._bg = self._make_background()

    def _font(self, size: int) -> ImageFont.ImageFont:
        if size in self._font_cache:
            return self._font_cache[size]
        font: ImageFont.ImageFont
        for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            font = ImageFont.load_default()
        self._font_cache[size] = font
        return font

    # -- main entry ------------------------------------------------------
    def render(
        self,
        view: View,
        base: SceneData | None,
        corrected: SceneData | None,
        opts: DrawOptions,
        scale: float = 2.0,
        closure_active: bool = False,
    ) -> tuple[Image.Image, np.ndarray]:
        img = self._bg.resize((int(self.width * scale), int(self.height * scale)), Image.BILINEAR)
        proj = Projector(view, self.width, self.height, scale=scale)
        draw = ImageDraw.Draw(img, "RGB")
        centers = base.p if base is not None else np.zeros((0, 3))

        if base is None or len(centers) == 0:
            return img.resize((self.width, self.height), Image.LANCZOS), np.zeros((0, 2))

        screen, depth, ok = proj.project(centers)
        scene_scale = max(float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))), 0.5)

        if opts.show_grid:
            self._draw_grid(draw, proj, scale, centers)

        if opts.show_axes:
            self._draw_axes(draw, proj, scale, scene_scale)

        if opts.show_ground_trace:
            self._draw_ground_trace(draw, proj, correcting=corrected, base=base, scale=scale)

        if opts.show_raw and corrected is not None:
            self._draw_path(draw, proj, base, scale, color_mode="raw")

        if opts.show_correction and corrected is not None:
            self._draw_correction(draw, proj, base, corrected, scale)

        main = corrected if corrected is not None else base
        if opts.show_frustums:
            self._draw_frustums(draw, proj, main, opts, scale, depth)

        self._draw_path(draw, proj, main, scale, color_mode="time")
        self._draw_markers(draw, proj, main, opts, scale)
        self._draw_selection(draw, proj, main, opts, scale)
        if opts.show_frustums:
            self._draw_highlight_frustum(draw, proj, main, opts, scale)

        if closure_active:
            self._draw_closure_link(draw, proj, base, corrected, scale)

        self._draw_scale(draw, proj, view, scale, scene_scale)
        out = img.resize((self.width, self.height), Image.LANCZOS)
        return out, screen

    # -- pieces ----------------------------------------------------------
    def _draw_grid(self, draw, proj: Projector, scale: float, centers: np.ndarray) -> None:
        span = max(float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))), 1.0)
        step = 1.0
        if span > 12:
            step = 2.0
        if span > 30:
            step = 5.0
        if span > 80:
            step = 10.0
        center = (centers.max(axis=0) + centers.min(axis=0)) * 0.5
        span = max(span, 1.0)
        half = int(min(30, max(4, (span * 1.6) / step)))
        z = 0.0
        for i in range(-half, half + 1):
            major = i % 5 == 0
            base_col = GRID_MAJOR if major else GRID
            w = max(1, int(scale))
            for along_x in (True, False):
                a = np.array(
                    [center[0] + i * step, center[1] - half * step, z]
                    if along_x
                    else [center[0] - half * step, center[1] + i * step, z]
                )
                b = np.array(
                    [center[0] + i * step, center[1] + half * step, z]
                    if along_x
                    else [center[0] + half * step, center[1] + i * step, z]
                )
                mid = (a + b) * 0.5
                dist = float(np.linalg.norm(mid[:2] - center[:2]))
                fade_amt = min(0.82, max(0.0, (dist / max(span, 0.5)) * 0.55))
                seg = proj.segment(a, b)
                if seg:
                    draw.line([seg[0], seg[1]], fill=fade(base_col, fade_amt), width=w)

    def _draw_axes(self, draw, proj: Projector, scale: float, scene_scale: float) -> None:
        L = max(0.35, scene_scale * 0.18)
        origin = np.array([0.0, 0.0, 0.0])
        for axis, color, label in ((0, AXIS_X, "X"), (1, AXIS_Y, "Y"), (2, AXIS_Z, "Z")):
            end = origin.copy()
            end[axis] = L
            seg = proj.segment(origin, end)
            if not seg:
                continue
            draw.line([seg[0], seg[1]], fill=color, width=max(1, int(2 * scale)))
            draw.text((seg[1][0] + 3 * scale, seg[1][1] - 6 * scale), label, font=self._font(int(10 * scale)), fill=color)

    def _draw_ground_trace(self, draw, proj: Projector, correcting, base: SceneData, scale: float) -> None:
        data = correcting if correcting is not None else base
        ground = data.p.copy()
        ground[:, 2] = 0.0
        self._polyline(draw, proj, ground, fade(MUTED, 0.35), 1.2 * scale, dash=6.0 * scale)

    def _polyline(self, draw, proj, pts, color, width, dash: float = 0.0) -> None:
        w = max(1, int(round(width)))
        acc = 0.0
        for i in range(len(pts) - 1):
            seg = proj.segment(pts[i], pts[i + 1])
            if seg is None:
                continue
            a = np.array(seg[0])
            b = np.array(seg[1])
            seg_len = float(np.linalg.norm(b - a))
            if seg_len < 1e-6:
                continue
            if dash <= 0:
                draw.line([tuple(a), tuple(b)], fill=color, width=w)
                acc += seg_len
                continue
            pos = 0.0
            period = dash * 2.0
            while pos < seg_len - 1e-9:
                phase = (acc + pos) % period
                on = phase < dash
                remaining = (dash - phase) if on else (period - phase)
                step = min(remaining, seg_len - pos)
                if step <= 1e-9:
                    break
                if on:
                    p0 = a + (b - a) * (pos / seg_len)
                    p1 = a + (b - a) * ((pos + step) / seg_len)
                    draw.line([tuple(p0), tuple(p1)], fill=color, width=w)
                pos += step
            acc += seg_len

    def _draw_path(self, draw, proj: Projector, data: SceneData, scale: float, color_mode: str) -> None:
        n = len(data.p)
        if n < 2:
            return
        if color_mode == "raw":
            self._polyline(draw, proj, data.p, fade(RAW_PATH, 0.3), 1.6 * scale)
            return
        width = 4.0 * scale
        self._polyline(draw, proj, data.p, fade((90, 160, 220), 0.58), width * 2.4)
        for i in range(n - 1):
            seg = proj.segment(data.p[i], data.p[i + 1])
            if seg is None:
                continue
            t = i / max(n - 2, 1)
            draw.line([seg[0], seg[1]], fill=gradient(t), width=max(1, int(width)))

    def _draw_correction(self, draw, proj, base: SceneData, corrected: SceneData, scale: float) -> None:
        mask = np.linalg.norm(corrected.p - base.p, axis=1) > 1e-4
        if not np.any(mask):
            return
        idx = np.where(mask)[0]
        stride = max(1, len(idx) // 28)
        for i in idx[::stride]:
            seg = proj.segment(base.p[i], corrected.p[i])
            if seg is not None:
                draw.line([seg[0], seg[1]], fill=fade(CORR_GHOST, 0.45), width=max(1, int(1.1 * scale)))

    def _draw_frustums(self, draw, proj, data: SceneData, opts: DrawOptions, scale: float, depth: np.ndarray) -> None:
        n = len(data.p)
        if n == 0:
            return
        idx = [int(i) for i in data.frustum_idx if 0 <= int(i) < n]
        if opts.max_frustums > 0 and len(idx) > opts.max_frustums:
            stride = int(math.ceil(len(idx) / opts.max_frustums))
            idx = idx[::stride]
        if len(idx) > 1:
            idx = [i for _, i in sorted(zip(depth[idx], idx), reverse=True)]

        for i in idx:
            if i in (opts.selected, opts.hover):
                continue
            t = i / max(n - 1, 1)
            col = fade(gradient(t), 0.30)
            width = max(1, int(1.3 * scale))
            p = data.p[i]
            s, d, ok = proj.project(data.corners[i])
            if not np.all(ok) or np.any(d <= 0.02):
                continue
            sp, dp, okp = proj.project(p[None, :])
            if not okp[0] or dp[0] <= 0.02:
                continue
            apex = tuple(sp[0])
            quad = [tuple(c) for c in s]
            for c in quad:
                draw.line([apex, c], fill=col, width=width)
            draw.line(quad + [quad[0]], fill=col, width=width)

    def _draw_highlight_frustum(self, draw, proj, data: SceneData, opts: DrawOptions, scale: float) -> None:
        n = len(data.p)
        for i, strong in ((opts.hover, False), (opts.selected, True)):
            if i is None or not (0 <= i < n) or i == opts.hover and opts.hover == opts.selected:
                continue
            p = data.p[i]
            s, d, ok = proj.project(data.corners[i])
            if not np.all(ok) or np.any(d <= 0.02):
                continue
            sp, dp, okp = proj.project(p[None, :])
            if not okp[0] or dp[0] <= 0.02:
                continue
            col = ACCENT if strong else gradient(i / max(n - 1, 1))
            width = max(1, int((2.8 if strong else 2.0) * scale))
            apex = tuple(sp[0])
            quad = [tuple(c) for c in s]
            for c in quad:
                draw.line([apex, c], fill=col, width=width)
            draw.line(quad + [quad[0]], fill=col, width=width)
            up_tip = p + data.up_vec[i] * (np.linalg.norm(data.corners[i][0] - p) * 0.5)
            st, dt_, okt = proj.project(up_tip[None, :])
            if okt[0] and dt_[0] > 0.02:
                draw.line([apex, tuple(st[0])], fill=col, width=width)

    def _draw_markers(self, draw, proj, data: SceneData, opts: DrawOptions, scale: float) -> None:
        n = len(data.p)
        if n == 0:
            return
        for i, color, label in ((0, GOOD, "START"), (n - 1, WARN, "END")):
            s, d, ok = proj.project(data.p[i][None, :])
            if not ok[0] or d[0] <= 0.02:
                continue
            c = tuple(s[0])
            r = 4.5 * scale
            draw.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=color, width=max(1, int(1.6 * scale)))
            draw.ellipse([c[0] - r * 0.38, c[1] - r * 0.38, c[0] + r * 0.38, c[1] + r * 0.38], fill=color)
            draw.text((c[0] + r + 3 * scale, c[1] - 6 * scale), label, font=self._font(int(9 * scale)), fill=color)

    def _draw_selection(self, draw, proj, data: SceneData, opts: DrawOptions, scale: float) -> None:
        i = opts.selected
        if i is None or not (0 <= i < len(data.p)):
            return
        p = data.p[i]
        foot = np.array([p[0], p[1], 0.0])
        s, d, ok = proj.project(np.stack([p, foot]))
        if not np.all(ok):
            return
        self._polyline(draw, proj, np.stack([p, foot]), fade(ACCENT, 0.45), 1.0 * scale, dash=4.0 * scale)
        # ring on the ground
        ang = np.linspace(0, 2 * math.pi, 33)
        r = max(0.05, np.linalg.norm(data.p.max(axis=0) - data.p.min(axis=0)) * 0.02)
        ring = np.stack([foot[0] + r * np.cos(ang), foot[1] + r * np.sin(ang), np.zeros_like(ang)], axis=1)
        self._polyline(draw, proj, ring, ACCENT, 1.2 * scale)

    def _draw_closure_link(self, draw, proj, base: SceneData, corrected, scale: float) -> None:
        if corrected is None or len(base.p) < 2:
            return
        # Gap BEFORE the correction: first vs last raw pose.
        a, b = base.p[0], base.p[-1]
        if np.linalg.norm(b - a) < 1e-4:
            return
        self._polyline(draw, proj, np.stack([a, b]), fade(BAD, 0.45), 1.6 * scale, dash=7.0 * scale)

    def _draw_scale(self, draw, proj: Projector, view: View, scale: float, scene_scale: float) -> None:
        target_px = 90.0 * scale
        # metres per pixel at the target plane
        m_per_px = 2.0 * view.distance * math.tan(math.radians(view.fov_deg) * 0.5) / (self.height * scale)
        raw = target_px * m_per_px
        nice = 1.0
        for cand in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100):
            nice = cand
            if cand >= raw:
                break
        length_px = nice / m_per_px
        x0 = 18 * scale
        y0 = (self.height - 22) * scale
        draw.line([(x0, y0), (x0 + length_px, y0)], fill=MUTED, width=max(1, int(2 * scale)))
        draw.line([(x0, y0 - 5 * scale), (x0, y0 + 5 * scale)], fill=MUTED, width=max(1, int(2 * scale)))
        draw.line([(x0 + length_px, y0 - 5 * scale), (x0 + length_px, y0 + 5 * scale)], fill=MUTED, width=max(1, int(2 * scale)))
        label = f"{nice:g} m"
        draw.text((x0, y0 - 20 * scale), label, font=self._font(int(10 * scale)), fill=MUTED)
