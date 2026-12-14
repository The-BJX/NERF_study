"""A small, dependency-light CPU renderer (z-buffer rasterizer) for textured meshes.

Why write our own instead of using Blender/pyrender?
  * The training server has no display and we do not want an OpenGL/OSMesa
    dependency there;
  * we need *exact* camera intrinsics/extrinsics so that the saved poses and the
    rendered pixels are consistent by construction (this is the usual silent
    failure mode when people generate NeRF data with a GUI tool).

The rasterizer is intentionally plain numpy: ~6.6k triangles at 512x512 with
2x2 supersampling takes well under a second per view on a normal CPU, which is
plenty for a 200-view synthetic dataset.

Conventions
-----------
Camera: OpenCV  (x right, y down, z forward), camera-to-world matrix `c2w`.
World:  right-handed, +Y up (MMD models are Y-up).
Images: 8-bit sRGB PNG, background composited, plus an alpha mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- color
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# --------------------------------------------------------------------------- camera
@dataclass
class Camera:
    """Pinhole camera in OpenCV convention."""

    c2w: np.ndarray                 # (4, 4) camera-to-world
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    near: float = 0.05
    far: float = 100.0

    @property
    def fov_x(self) -> float:
        return 2.0 * np.arctan(0.5 * self.width / self.fx)

    @staticmethod
    def look_at(eye, target, up=(0.0, 1.0, 0.0), fov_deg=40.0, width=512, height=512,
                near=0.05, far=100.0) -> "Camera":
        eye = np.asarray(eye, np.float64)
        target = np.asarray(target, np.float64)
        up = np.asarray(up, np.float64)

        z = target - eye
        z /= np.linalg.norm(z)                      # forward (+Z, OpenCV)
        x = np.cross(up, z)
        if np.linalg.norm(x) < 1e-8:                # looking straight up/down
            x = np.cross((0.0, 0.0, 1.0), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)                          # +Y points down

        c2w = np.eye(4)
        c2w[:3, 0] = x
        c2w[:3, 1] = y
        c2w[:3, 2] = z
        c2w[:3, 3] = eye

        f = 0.5 * width / np.tan(0.5 * np.deg2rad(fov_deg))
        return Camera(c2w=c2w, fx=f, fy=f, cx=0.5 * width, cy=0.5 * height,
                      width=width, height=height, near=near, far=far)

    def intrinsics(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)

    def world_to_camera(self) -> np.ndarray:
        """(4,4) world->camera."""
        w2c = np.eye(4)
        R = self.c2w[:3, :3]
        t = self.c2w[:3, 3]
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ t
        return w2c


# ----------------------------------------------------------------------------- mesh
@dataclass
class RenderMaterial:
    name: str
    albedo: np.ndarray        # (H, W, 3) linear RGB
    alpha: float = 1.0
    metallic: float = 0.0
    roughness: float = 0.5
    depth_bias: float = 0.0   # camera-space z offset, resolves coplanar layers


@dataclass
class Mesh:
    positions: np.ndarray     # (V, 3) float32
    normals: np.ndarray       # (V, 3) float32
    uvs: np.ndarray           # (V, 2) float32  (v flipped to image convention)
    tris: np.ndarray          # (T, 3) int32
    tri_mat: np.ndarray       # (T,) int32
    materials: list[RenderMaterial] = field(default_factory=list)

    def transformed(self, scale: float, center: np.ndarray) -> "Mesh":
        return Mesh(positions=(self.positions - center) * scale,
                    normals=self.normals.copy(), uvs=self.uvs,
                    tris=self.tris, tri_mat=self.tri_mat, materials=self.materials)

    def bounds(self):
        return self.positions.min(0), self.positions.max(0)


def make_uv_flip(uvs: np.ndarray) -> np.ndarray:
    """PMX/OBJ UVs are bottom-up; images are top-down."""
    out = uvs.copy()
    out[:, 1] = 1.0 - out[:, 1]
    return out


# ------------------------------------------------------------------------ lighting
@dataclass
class Lighting:
    """Three-point studio lighting, all directions point *towards* the light."""

    key_dir: tuple = (-0.35, 0.75, 0.55)
    key_color: tuple = (1.00, 0.96, 0.90)
    key_intensity: float = 1.55
    fill_dir: tuple = (0.85, 0.15, 0.45)
    fill_color: tuple = (0.75, 0.84, 1.00)
    fill_intensity: float = 0.55
    rim_dir: tuple = (0.15, -0.55, -0.85)
    rim_color: tuple = (1.00, 0.88, 0.72)
    rim_intensity: float = 0.60
    ambient: float = 0.22
    sky_color: tuple = (0.78, 0.84, 0.95)
    ground_color: tuple = (0.42, 0.40, 0.38)
    specular: float = 0.22
    shininess: float = 48.0
    fresnel: float = 0.10


def _sample_tex(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample (H,W,C) texture at uv in [0,1] (v top-down), clamped."""
    h, w = tex.shape[:2]
    x = np.clip(uv[:, 0], 0.0, 1.0) * (w - 1)
    y = np.clip(uv[:, 1], 0.0, 1.0) * (h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy) +
            c01 * (1 - fx) * fy + c11 * fx * fy)


def shade(normals_world, view_dirs, uv, mat_idx, materials, light: Lighting):
    """Vectorised shading over all covered pixels."""
    n = normals_world
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    facing = np.sum(n * view_dirs, axis=1, keepdims=True)
    n = np.where(facing > 0, -n, n)          # two-sided shading

    albedo = np.zeros((len(n), 3), np.float32)
    metallic = np.zeros(len(n), np.float32)
    roughness = np.full(len(n), 0.5, np.float32)
    alpha = np.ones(len(n), np.float32)
    for i, mat in enumerate(materials):
        sel = mat_idx == i
        if not np.any(sel):
            continue
        tex = _sample_tex(mat.albedo, uv[sel])
        albedo[sel] = tex
        metallic[sel] = mat.metallic
        roughness[sel] = mat.roughness
        alpha[sel] = mat.alpha

    def normalize3(v):
        return np.asarray(v, np.float32) / np.linalg.norm(v)

    key = normalize3(light.key_dir)
    fill = normalize3(light.fill_dir)
    rim = normalize3(light.rim_dir)

    d_key = np.clip(n @ key, 0, 1)[:, None] * (np.asarray(light.key_color, np.float32) * light.key_intensity)
    d_fill = np.clip(n @ fill, 0, 1)[:, None] * (np.asarray(light.fill_color, np.float32) * light.fill_intensity)
    d_rim = np.clip(n @ rim, 0, 1)[:, None] * (np.asarray(light.rim_color, np.float32) * light.rim_intensity)

    hemi = 0.5 + 0.5 * n[:, 1:2]
    amb = light.ambient * (hemi * np.asarray(light.sky_color, np.float32) +
                          (1 - hemi) * np.asarray(light.ground_color, np.float32))

    diffuse = d_key + d_fill + d_rim + amb
    color = albedo * diffuse

    # Blinn-Phong highlight, slightly tinted by the base colour (metal-ish)
    h_key = key - view_dirs
    h_key /= np.maximum(np.linalg.norm(h_key, axis=1, keepdims=True), 1e-8)
    spec = np.clip(np.sum(n * h_key, axis=1, keepdims=True), 0, 1) ** light.shininess
    spec = spec * light.specular * (0.35 + 0.65 * metallic[:, None]) * light.key_intensity
    color = color + spec * (0.25 + 0.75 * albedo)

    # Fresnel rim: makes silhouettes read well against the background
    cos_v = np.abs(np.sum(n * view_dirs, axis=1, keepdims=True))
    fres = light.fresnel * (1.0 - cos_v) ** 2
    color = color + fres * albedo * 0.8

    # Soft filmic shoulder + sRGB encode
    color = color / (1.0 + 0.35 * color)
    return linear_to_srgb(color), alpha


# -------------------------------------------------------------------------- render
def render(mesh: Mesh, cam: Camera, ssaa: int = 2, light: Lighting | None = None,
           bg=(0.94, 0.95, 0.96), return_buffers: bool = False):
    """Rasterize the mesh and return dict(rgb=uint8 HxWx3, alpha=float HxW, mask=bool).

    ``bg`` is an sRGB colour used to composite the (opaque) object; a constant
    background is what NeRF's alpha-compositing convention expects.
    """
    light = light or Lighting()
    W, H = cam.width * ssaa, cam.height * ssaa
    fx, fy = cam.fx * ssaa, cam.fy * ssaa
    cx, cy = cam.cx * ssaa, cam.cy * ssaa

    R = cam.c2w[:3, :3]
    t = cam.c2w[:3, 3]
    pos = (mesh.positions.astype(np.float64) - t) @ R
    nrm = mesh.normals.astype(np.float64) @ R

    z = pos[:, 2]
    valid_v = z > cam.near

    zbuf = np.full((H, W), np.inf, np.float32)
    uv_buf = np.zeros((H, W, 2), np.float32)
    nrm_buf = np.zeros((H, W, 3), np.float32)
    mat_buf = np.full((H, W), -1, np.int16)

    tris = mesh.tris
    tri_mat = mesh.tri_mat
    ok = valid_v[tris].all(1)
    tris = tris[ok]
    tri_mat = tri_mat[ok]

    sx = fx * pos[:, 0] / np.where(valid_v, z, 1.0) + cx
    sy = fy * pos[:, 1] / np.where(valid_v, z, 1.0) + cy

    x0f = np.minimum(np.minimum(sx[tris[:, 0]], sx[tris[:, 1]]), sx[tris[:, 2]])
    x1f = np.maximum(np.maximum(sx[tris[:, 0]], sx[tris[:, 1]]), sx[tris[:, 2]])
    y0f = np.minimum(np.minimum(sy[tris[:, 0]], sy[tris[:, 1]]), sy[tris[:, 2]])
    y1f = np.maximum(np.maximum(sy[tris[:, 0]], sy[tris[:, 1]]), sy[tris[:, 2]])

    x0 = np.clip(np.floor(x0f).astype(np.int32), 0, W - 1)
    x1 = np.clip(np.ceil(x1f).astype(np.int32), 0, W - 1)
    y0 = np.clip(np.floor(y0f).astype(np.int32), 0, H - 1)
    y1 = np.clip(np.ceil(y1f).astype(np.int32), 0, H - 1)
    keep = (x1 >= x0) & (y1 >= y0) & (x1f >= 0) & (x0f < W) & (y1f >= 0) & (y0f < H)

    tris, tri_mat = tris[keep], tri_mat[keep]
    bias = np.array([m.depth_bias for m in mesh.materials], np.float32)[tri_mat]
    x0, x1, y0, y1 = x0[keep], x1[keep], y0[keep], y1[keep]
    uv = mesh.uvs

    xy = [np.stack([sx[tris[:, k]], sy[tris[:, k]], z[tris[:, k]]], 1) for k in range(3)]
    uv3 = [uv[tris[:, k]] for k in range(3)]
    nrm3 = [nrm[tris[:, k]] for k in range(3)]

    for i in range(len(tris)):
        bx0, bx1, by0, by1 = x0[i], x1[i], y0[i], y1[i]
        if bx1 < bx0 or by1 < by0:
            continue
        p = xy[0][i], xy[1][i], xy[2][i]
        ax, ay = p[1][0] - p[0][0], p[1][1] - p[0][1]
        bx, by = p[2][0] - p[0][0], p[2][1] - p[0][1]
        area = ax * by - ay * bx
        if abs(area) < 1e-12:
            continue

        xs = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
        nx, ny = len(xs), len(ys)
        X = xs[None, :]
        Y = ys[:, None]

        # Edge functions (barycentric numerators)
        w0 = ((p[2][0] - p[1][0]) * (Y - p[1][1]) - (p[2][1] - p[1][1]) * (X - p[1][0]))
        w1 = ((p[0][0] - p[2][0]) * (Y - p[2][1]) - (p[0][1] - p[2][1]) * (X - p[2][0]))
        b0 = w0 / area
        b1 = w1 / area
        b2 = 1.0 - b0 - b1
        inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
        if not inside.any():
            continue

        zz = b0 * p[0][2] + b1 * p[1][2] + b2 * p[2][2] + bias[i]
        sub = zbuf[by0:by1 + 1, bx0:bx1 + 1]
        hit = inside & (zz < sub)
        if not hit.any():
            continue

        sub[hit] = zz[hit]
        mat_buf[by0:by1 + 1, bx0:bx1 + 1][hit] = tri_mat[i]
        uv_buf[by0:by1 + 1, bx0:bx1 + 1][hit] = (
            b0[..., None] * uv3[0][i] + b1[..., None] * uv3[1][i] + b2[..., None] * uv3[2][i])[hit]
        nrm_buf[by0:by1 + 1, bx0:bx1 + 1][hit] = (
            b0[..., None] * nrm3[0][i] + b1[..., None] * nrm3[1][i] + b2[..., None] * nrm3[2][i])[hit]

    covered = zbuf < np.inf
    alpha = covered.astype(np.float32)

    rgb = np.empty((H, W, 3), np.float32)
    # shaded pixels are already sRGB-encoded, so the background is written as-is
    rgb[:] = np.asarray(bg, np.float32)[None, None, :]
    if covered.any():
        ys, xs = np.nonzero(covered)
        pix = np.stack([xs + 0.5, ys + 0.5], 1)
        ndc = np.stack([(pix[:, 0] - cx) / fx, (pix[:, 1] - cy) / fy, np.ones(len(pix))], 1)
        view = ndc @ R.T
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-8)
        col, _ = shade(nrm_buf[ys, xs], view, uv_buf[ys, xs], mat_buf[ys, xs],
                       mesh.materials, light)
        rgb[ys, xs] = col

    if ssaa > 1:
        rgb = rgb.reshape(H // ssaa, ssaa, W // ssaa, ssaa, 3).mean((1, 3))
        alpha = alpha.reshape(H // ssaa, ssaa, W // ssaa, ssaa).mean((1, 3))

    out = dict(rgb=(rgb * 255.0 + 0.5).astype(np.uint8),
               alpha=alpha.astype(np.float32),
               mask=alpha > 0.5)
    if return_buffers:
        out.update(depth=zbuf, uv=uv_buf, normal=nrm_buf, mat=mat_buf)
    return out
