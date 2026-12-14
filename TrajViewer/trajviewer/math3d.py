"""Small, dependency-free 3D math helpers used by TrajViewer.

Conventions
-----------
* Quaternions are stored as ``(w, x, y, z)`` float64 arrays and represent
  rotations of a vector: ``v_world = q * v_body``.
* Rotation matrices are ``3x3``, ``R_world_from_cam`` (a.k.a. camera-to-world).
* Camera axes follow OpenCV/Android: ``+X`` right, ``+Y`` down, ``+Z`` forward.
* World axes are Z-up: the complementary filter keeps gravity along ``+Z``;
  the yaw origin is arbitrary because no magnetometer is used.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Quaternions
# --------------------------------------------------------------------------- #
def q_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, EPS)


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def q_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def q_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` (3,) or ``(N,3)`` by ``q`` (4,)."""
    q = q_normalize(q)
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def q_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Inverse rotation: world -> body."""
    q = q_normalize(q)
    return q_rotate(q_conj(q), v)


def q_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < EPS:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    half = 0.5 * angle
    s = np.sin(half)
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s])


def q_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest rotation taking direction ``a`` to direction ``b``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / max(np.linalg.norm(a), EPS)
    b = b / max(np.linalg.norm(b), EPS)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d < -1.0 + 1e-9:
        # 180 degrees: any perpendicular axis works.
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        return q_from_axis_angle(axis, np.pi)
    axis = np.cross(a, b)
    s = np.sqrt(2.0 * (1.0 + d))
    return q_normalize(np.array([0.5 * s, axis[0] / s, axis[1] / s, axis[2] / s]))


def q_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation, taking the short path."""
    a = q_normalize(a)
    b = q_normalize(b)
    d = float(np.dot(a, b))
    if d < 0.0:
        b = -b
        d = -d
    if d > 0.9995:
        return q_normalize(a + t * (b - a))
    theta0 = np.arccos(np.clip(d, -1.0, 1.0))
    theta = theta0 * t
    s0 = np.sin(theta0 - theta) / np.sin(theta0)
    s1 = np.sin(theta) / np.sin(theta0)
    return q_normalize(s0 * a + s1 * b)


def q_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Geodesic angle in radians between two orientations (short path)."""
    a = q_normalize(a)
    b = q_normalize(b)
    d = abs(float(np.dot(a, b)))
    return float(2.0 * np.arccos(np.clip(d, -1.0, 1.0)))


def q_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_q(m: np.ndarray) -> np.ndarray:
    """Robust rotation matrix -> quaternion (Shepperd's method)."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q_normalize(q)


# --------------------------------------------------------------------------- #
# Rotation matrices
# --------------------------------------------------------------------------- #
def rot_log(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    m = np.asarray(m, dtype=np.float64)
    cos_theta = (np.trace(m) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = np.arccos(cos_theta)
    if theta < 1e-9:
        return np.zeros(3)
    if np.pi - theta < 1e-6:
        # Near pi: use the symmetric part to recover the axis.
        a = (m + np.eye(3)) * 0.5
        axis = np.sqrt(np.maximum(np.diag(a), 0.0))
        # Fix signs consistently.
        k = int(np.argmax(axis))
        if axis[k] < EPS:
            return np.zeros(3)
        axis = axis * np.sign(a[k, :] + EPS)
        axis = axis / max(np.linalg.norm(axis), EPS)
        return axis * theta
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2.0 * np.sin(theta))
    return axis * theta


def rot_exp(rv: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (Rodrigues)."""
    rv = np.asarray(rv, dtype=np.float64)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.eye(3)
    axis = rv / theta
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def look_at_rotation(forward: np.ndarray, up_hint: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Camera rotation from a forward direction and an up hint (world <- cam).

    Follows the OpenCV/Android camera convention: ``+X`` right, ``+Y`` down,
    ``+Z`` forward.  With a level camera this puts ``Y`` along world ``-Z``.
    """
    z = np.asarray(forward, dtype=np.float64)
    z = z / max(np.linalg.norm(z), EPS)
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x = x / max(np.linalg.norm(x), EPS)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# --------------------------------------------------------------------------- #
# Camera geometry
# --------------------------------------------------------------------------- #
def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, EPS)


def camera_frustum_rays(intr: dict, aspect_ratio: float | None = None) -> np.ndarray:
    """Unit-ish rays through the four image corners, in camera coordinates.

    ``intr`` holds ``width``, ``height``, ``fx``, ``fy``, ``cx``, ``cy``.
    Returned rays are ordered top-left, top-right, bottom-right, bottom-left.
    """
    w = float(intr["width"])
    h = float(intr["height"])
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    rays = []
    for x, y in corners:
        r = np.array([(x - cx) / fx, (y - cy) / fy, 1.0])
        rays.append(r / np.linalg.norm(r))
    return np.asarray(rays)


def rotate_intrinsics(intr: dict, rotation_deg: int) -> dict:
    """Rotate an intrinsics dict for a clockwise image rotation.

    ``rotation_deg`` is the angle applied to the image for display, matching
    Android's ``SENSOR_ORIENTATION`` / JPEG orientation semantics: 90 means the
    encoded raster must be rotated 90 degrees clockwise to appear upright.
    """
    rot = int(rotation_deg) % 360
    w = float(intr["width"])
    h = float(intr["height"])
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    if rot == 0:
        out = dict(intr)
        out.update(width=int(w), height=int(h), fx=fx, fy=fy, cx=cx, cy=cy)
        return out
    if rot == 90:
        # (x, y) -> (h - y, x)
        return dict(
            intr,
            width=int(h),
            height=int(w),
            fx=fy,
            fy=fx,
            cx=h - cy,
            cy=cx,
        )
    if rot == 180:
        return dict(intr, width=int(w), height=int(h), fx=fx, fy=fy, cx=w - cx, cy=h - cy)
    if rot == 270:
        # (x, y) -> (y, w - x)
        return dict(
            intr,
            width=int(h),
            height=int(w),
            fx=fy,
            fy=fx,
            cx=cy,
            cy=w - cx,
        )
    raise ValueError(f"unsupported rotation {rotation_deg}")


def camera_roll(rotation_deg: int) -> np.ndarray:
    """Rotation of the camera axes that accompanies :func:`rotate_intrinsics`.

    Rotating the image clockwise by 90 degrees is the same as keeping the image
    and rolling the camera 90 degrees counter-clockwise about its optical axis,
    i.e. ``X' = -Y, Y' = X``.  The matrix returned here maps display-camera
    coordinates into raster-camera coordinates.
    """
    rot = int(rotation_deg) % 360
    if rot == 0:
        return np.eye(3)
    if rot == 90:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if rot == 180:
        return np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    if rot == 270:
        return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError(f"unsupported rotation {rotation_deg}")


# --------------------------------------------------------------------------- #
# Interpolation helpers
# --------------------------------------------------------------------------- #
def sample_quaternions(t_src: np.ndarray, q_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Slerp a quaternion track at ``t_dst`` (clamped outside the source range)."""
    t_src = np.asarray(t_src, dtype=np.float64)
    t_dst = np.asarray(t_dst, dtype=np.float64)
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 2)
    t0 = t_src[idx]
    t1 = t_src[idx + 1]
    span = np.maximum(t1 - t0, EPS)
    u = np.clip((t_dst - t0) / span, 0.0, 1.0)
    out = np.empty((len(t_dst), 4))
    for i in range(len(t_dst)):
        out[i] = q_slerp(q_src[idx[i]], q_src[idx[i] + 1], float(u[i]))
    return out


def sample_vectors(t_src: np.ndarray, v_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Linear interpolation of a vector track, clamped at both ends."""
    t_src = np.asarray(t_src, dtype=np.float64)
    t_dst = np.asarray(t_dst, dtype=np.float64)
    if len(t_src) == 1:
        return np.repeat(v_src[:1], len(t_dst), axis=0)
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 2)
    t0 = t_src[idx]
    t1 = t_src[idx + 1]
    span = np.maximum(t1 - t0, EPS)
    u = np.clip((t_dst - t0) / span, 0.0, 1.0)[:, None]
    return v_src[idx] * (1.0 - u) + v_src[idx + 1] * u
