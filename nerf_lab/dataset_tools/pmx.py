"""Minimal PMX (MikuMikuDance) reader.

Only the parts needed for offline rendering are implemented: header, vertices
(with bone weights, kept for completeness), faces, texture table and materials.

Reference: PMX 2.0 / 2.1 specification
    https://gist.github.com/felixjones/f8a06bd48f9da9a4539f

The reader is deliberately dependency-free (numpy only) so the dataset builder
runs on any machine, including the training server.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"PMX "


class PMXFormatError(RuntimeError):
    pass


@dataclass
class Material:
    name: str
    name_en: str
    diffuse: np.ndarray      # (4,)  RGBA, straight alpha
    specular: np.ndarray     # (3,)
    shininess: float
    ambient: np.ndarray      # (3,)
    flags: int               # bit0: no cull, bit1: no shadow, ... bit4: has edge
    edge_color: np.ndarray   # (4,)
    edge_size: float
    texture: int             # index into PMX.textures, -1 = none
    sphere_texture: int      # index into PMX.textures, -1 = none
    sphere_mode: int         # 0 none, 1 multiply, 2 add, 3 sub-texture
    toon_flag: int           # 0 = texture reference, 1 = internal ramp
    toon_index: int
    memo: str
    surface_count: int       # number of *indices* (3 x triangles)


@dataclass
class PMXModel:
    path: str
    version: float
    name: str
    name_en: str
    comment: str
    positions: np.ndarray        # (V, 3) float32
    normals: np.ndarray          # (V, 3) float32
    uvs: np.ndarray              # (V, 2) float32
    faces: np.ndarray            # (F, 3) int32
    textures: list[str] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    bone_count: int = 0
    morph_count: int = 0

    # ---------------------------------------------------------------- helpers
    @property
    def triangles(self) -> np.ndarray:
        """(T, 3) int32 triangle vertex indices."""
        return self.faces

    def material_triangles(self):
        """Yield (material, triangle_indices) slices following surface_count order."""
        tri = 0
        for mat in self.materials:
            n = mat.surface_count // 3
            yield mat, slice(tri, tri + n)
            tri += n

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.positions.min(0), self.positions.max(0)


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.off = 0
        self.encoding = 0
        self.extra_uv = 0
        self.idx = dict(vertex=4, texture=4, material=4, bone=4, morph=4, rigid=4)

    # -- primitives ---------------------------------------------------------
    def take(self, n: int) -> bytes:
        if self.off + n > len(self.data):
            raise PMXFormatError(f"unexpected end of file at {self.off} (+{n})")
        out = self.data[self.off:self.off + n]
        self.off += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def i8(self) -> int:
        return struct.unpack("<b", self.take(1))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.take(2))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def f32s(self, n: int) -> np.ndarray:
        return np.frombuffer(self.take(4 * n), dtype="<f4").astype(np.float64)

    def text(self) -> str:
        n = self.i32()
        raw = self.take(n)
        if self.encoding == 0:
            return raw.decode("utf-16-le", errors="replace").rstrip("\x00")
        return raw.decode("utf-8", errors="replace").rstrip("\x00")

    def index(self, kind: str) -> int:
        size = self.idx[kind]
        if size == 1:
            return self.i8()
        if size == 2:
            return self.i16()
        if size == 4:
            return self.i32()
        raise PMXFormatError(f"bad index size {size} for {kind}")


def load_pmx(path: str) -> PMXModel:
    with open(path, "rb") as fh:
        data = fh.read()
    r = _Reader(data)

    if r.take(4) != MAGIC:
        raise PMXFormatError(f"{path}: not a PMX file")
    version = r.f32()

    n_globals = r.u8()
    if n_globals < 8:
        raise PMXFormatError(f"{path}: unsupported globals count {n_globals}")
    g = [r.u8() for _ in range(n_globals)]
    r.encoding = g[0]                    # 0 = UTF-16LE, 1 = UTF-8
    r.extra_uv = g[1]
    r.idx = dict(vertex=g[2], texture=g[3], material=g[4],
                 bone=g[5], morph=g[6], rigid=g[7])

    name = r.text()
    name_en = r.text()
    comment = r.text()
    r.text()  # english comment

    # ------------------------------------------------------------------ vertices
    n_vert = r.i32()
    positions = np.empty((n_vert, 3), np.float32)
    normals = np.empty((n_vert, 3), np.float32)
    uvs = np.empty((n_vert, 2), np.float32)
    for i in range(n_vert):
        positions[i] = r.f32s(3)
        normals[i] = r.f32s(3)
        uvs[i] = r.f32s(2)
        if r.extra_uv:
            r.take(16 * r.extra_uv)
        weight_type = r.u8()
        if weight_type == 0:      # BDEF1
            r.index("bone")
        elif weight_type == 1:    # BDEF2
            r.index("bone"); r.index("bone"); r.f32()
        elif weight_type == 2:    # BDEF4
            for _ in range(4):
                r.index("bone")
            r.f32s(4)
        elif weight_type == 3:    # SDEF
            r.index("bone"); r.index("bone"); r.f32()
            r.f32s(9)
        elif weight_type == 4:    # QDEF
            for _ in range(4):
                r.index("bone")
            r.f32s(4)
        else:
            raise PMXFormatError(f"{path}: bad weight type {weight_type} at vertex {i}")
        r.f32()  # edge scale

    # --------------------------------------------------------------------- faces
    n_index = r.i32()
    if n_index % 3:
        raise PMXFormatError(f"{path}: face index count {n_index} not divisible by 3")
    flat = np.empty(n_index, np.int32)
    size = r.idx["vertex"]
    fmt = {1: "<i1", 2: "<i2", 4: "<i4"}[size]
    flat[:] = np.frombuffer(r.take(n_index * size), dtype=fmt)
    faces = flat.reshape(-1, 3)

    # ------------------------------------------------------------------ textures
    n_tex = r.i32()
    textures = [r.text() for _ in range(n_tex)]

    # ----------------------------------------------------------------- materials
    n_mat = r.i32()
    materials: list[Material] = []
    for _ in range(n_mat):
        mat = Material(
            name=r.text(), name_en=r.text(),
            diffuse=r.f32s(4), specular=r.f32s(3), shininess=r.f32(),
            ambient=r.f32s(3), flags=r.u8(), edge_color=r.f32s(4), edge_size=r.f32(),
            texture=r.index("texture"), sphere_texture=r.index("texture"),
            sphere_mode=r.u8(), toon_flag=r.u8(), toon_index=0, memo="",
            surface_count=0,
        )
        if mat.toon_flag == 0:
            mat.toon_index = r.index("texture")
        else:
            mat.toon_index = r.u8()
        mat.memo = r.text()
        mat.surface_count = r.i32()
        materials.append(mat)

    # ---------------------------------------------------- bones (optional, skip)
    bone_count = 0
    morph_count = 0
    try:
        bone_count = r.i32()
        for _ in range(bone_count):
            r.text(); r.text()
            r.f32s(3)             # position
            r.index("bone")       # parent
            r.i32()               # layer
            flags = r.u16()
            if flags & 0x0001:
                r.f32s(3)         # tail position
            else:
                r.index("bone")
            if flags & 0x0100:
                r.index("bone"); r.f32()
            if flags & 0x0200:
                r.f32s(3)
            if flags & 0x0400:
                r.f32s(6)
            if flags & 0x0800:
                r.i32()
            if flags & 0x2000:
                r.index("bone"); r.i32(); r.f32()
                for _ in range(r.i32()):
                    r.index("bone")
                    if r.u8():
                        r.f32s(6)
        morph_count = r.i32()
    except PMXFormatError:
        # Truncated/custom files are fine - we only need geometry + materials.
        pass

    return PMXModel(
        path=path, version=version, name=name, name_en=name_en, comment=comment,
        positions=positions, normals=normals, uvs=uvs, faces=faces,
        textures=textures, materials=materials,
        bone_count=bone_count, morph_count=morph_count,
    )


def resolve_texture(pmx_path: str, tex: str) -> str | None:
    """PMX texture paths are usually relative, sometimes with windows separators."""
    if not tex:
        return None
    base = os.path.dirname(os.path.abspath(pmx_path))
    rel = tex.replace("\\", "/")
    cand = os.path.normpath(os.path.join(base, rel))
    if os.path.exists(cand):
        return cand
    # Some models reference textures by bare filename in a sibling folder.
    alt = os.path.normpath(os.path.join(base, os.path.basename(rel)))
    if os.path.exists(alt):
        return alt
    return None


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        m = load_pmx(p)
        lo, hi = m.bounds()
        print(f"== {os.path.basename(p)}  PMX {m.version}")
        print(f"   name={m.name!r} ({m.name_en!r})")
        print(f"   verts={len(m.positions)} tris={len(m.faces)} "
              f"materials={len(m.materials)} textures={len(m.textures)} bones={m.bone_count}")
        print(f"   bbox lo={np.round(lo, 4)} hi={np.round(hi, 4)} size={np.round(hi - lo, 4)}")
        for i, t in enumerate(m.textures):
            print(f"   tex[{i}] {t!r} -> {resolve_texture(p, t)}")
        tri = 0
        for mat in m.materials:
            print(f"   mat[{mat.name}] tris={mat.surface_count // 3} "
                  f"diffuse={np.round(mat.diffuse, 3)} tex={mat.texture} "
                  f"sphere={mat.sphere_texture}/{mat.sphere_mode} toon={mat.toon_index} "
                  f"flags={mat.flags}")
            tri += mat.surface_count // 3
        print(f"   material tris sum={tri} == {len(m.faces)}")
