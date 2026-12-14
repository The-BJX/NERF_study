"""Turn a PMX model into the renderer's Mesh representation."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .pmx import PMXModel, load_pmx, resolve_texture
from .raster import Mesh, RenderMaterial, make_uv_flip, srgb_to_linear


def _load_texture(path: str | None, fallback=(1.0, 1.0, 1.0)) -> np.ndarray:
    if not path or not os.path.exists(path):
        tex = np.zeros((4, 4, 3), np.float32)
        tex[:] = fallback
        return tex
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, np.float32) / 255.0
    return srgb_to_linear(arr)


def pmx_to_mesh(pmx: PMXModel, drop_invisible: bool = True) -> Mesh:
    """Build a Mesh, dropping fully transparent materials (MMD effect leftovers)."""
    keep_mats = []
    for mat in pmx.materials:
        if mat.surface_count == 0:
            continue
        if drop_invisible and mat.diffuse[3] < 0.01:
            continue
        keep_mats.append(mat)

    tri_blocks, tri_mat = [], []
    base = 0
    for i, mat in enumerate(keep_mats):
        n = mat.surface_count // 3
        tri_blocks.append(pmx.faces[base:base + n])
        tri_mat.append(np.full(n, i, np.int32))
        base += n
    # any trailing faces not covered by materials are dropped
    tris = np.concatenate(tri_blocks) if tri_blocks else np.zeros((0, 3), np.int32)
    tri_mat = np.concatenate(tri_mat) if tri_mat else np.zeros(0, np.int32)

    materials = []
    for i, mat in enumerate(keep_mats):
        tex_path = resolve_texture(pmx.path, pmx.textures[mat.texture]) if mat.texture >= 0 else None
        albedo = _load_texture(tex_path, fallback=tuple(np.clip(mat.diffuse[:3], 0, 1)))
        albedo = albedo * mat.diffuse[None, None, :3].astype(np.float32)
        materials.append(RenderMaterial(
            name=mat.name, albedo=albedo.astype(np.float32),
            alpha=float(mat.diffuse[3]), metallic=0.35, roughness=0.35,
            # MMD weapons stack several coplanar decal layers; a tiny per-layer
            # depth offset makes the rasteriser deterministic instead of
            # speckling where two surfaces share a plane.
            depth_bias=-1e-4 * i))

    return Mesh(positions=pmx.positions.astype(np.float32),
                normals=pmx.normals.astype(np.float32),
                uvs=make_uv_flip(pmx.uvs).astype(np.float32),
                tris=tris.astype(np.int32), tri_mat=tri_mat,
                materials=materials)


def load_mesh(path: str, drop_invisible: bool = True) -> Mesh:
    return pmx_to_mesh(load_pmx(path), drop_invisible=drop_invisible)


def sample_surface_points(mesh: Mesh, n: int, rng: np.random.Generator):
    """Area-weighted surface samples with texture colour -> 3DGS initialisation."""
    p0 = mesh.positions[mesh.tris[:, 0]]
    p1 = mesh.positions[mesh.tris[:, 1]]
    p2 = mesh.positions[mesh.tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    pdf = area / area.sum()
    tri = rng.choice(len(mesh.tris), size=n, p=pdf)

    u = rng.random(n)
    v = rng.random(n)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v
    pts = (p0[tri] * w[:, None] + p1[tri] * u[:, None] + p2[tri] * v[:, None])

    uv = (mesh.uvs[mesh.tris[tri, 0]] * w[:, None] +
          mesh.uvs[mesh.tris[tri, 1]] * u[:, None] +
          mesh.uvs[mesh.tris[tri, 2]] * v[:, None])
    cols = np.zeros((n, 3), np.float32)
    for i, mat in enumerate(mesh.materials):
        sel = mesh.tri_mat[tri] == i
        if not np.any(sel):
            continue
        h, w_ = mat.albedo.shape[:2]
        px = np.clip((uv[sel, 0] * (w_ - 1)).astype(int), 0, w_ - 1)
        py = np.clip((uv[sel, 1] * (h - 1)).astype(int), 0, h - 1)
        cols[sel] = mat.albedo[py, px]
    return pts.astype(np.float32), cols.astype(np.float32)
