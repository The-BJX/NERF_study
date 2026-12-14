"""Loop-closure de-drifting under the "first and last frame coincide" prior.

A handheld NeRF take is normally shot as a loop: the operator walks back to the
starting viewpoint so that the first and the last frame see the same thing.  The
IMU-only trajectory cannot know that, so it ends up a few centimetres (good
take) or a few hundred metres (bad take) away from where it started.

Given that prior, the tool builds a per-frame correction that is exactly zero at
the first frame and exactly the measured closure error at the last frame, and
blends it in between.  Translation and rotation are corrected independently,
which keeps the two error sources from contaminating each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import math3d
from .solve import PoseSet


@dataclass
class ClosureOptions:
    enabled: bool = True
    mode: str = "motion"  # motion | smooth | linear
    strength: float = 1.0
    correct_translation: bool = True
    correct_rotation: bool = True


@dataclass
class ClosureInfo:
    enabled: bool
    mode: str
    strength: float
    translation_error_m: float = 0.0
    rotation_error_deg: float = 0.0
    translation_error_after_m: float = 0.0
    rotation_error_after_deg: float = 0.0
    max_shift_m: float = 0.0
    mean_shift_m: float = 0.0
    max_rotation_shift_deg: float = 0.0
    weight_translation: np.ndarray | None = None
    weight_rotation: np.ndarray | None = None
    applied: bool = False


def measure(poses: PoseSet) -> tuple[float, float]:
    """Translation (m) and rotation (deg) between the last and the first frame."""
    if len(poses) < 2:
        return 0.0, 0.0
    dt = float(np.linalg.norm(poses.p[-1] - poses.p[0]))
    d_rot = poses.R[0] @ poses.R[-1].T
    ang = math.degrees(float(np.linalg.norm(math3d.rot_log(d_rot))))
    return dt, ang


def _time_weights(t_s: np.ndarray) -> np.ndarray:
    span = float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0
    if span <= 0:
        return np.linspace(0.0, 1.0, len(t_s))
    return np.clip((t_s - t_s[0]) / span, 0.0, 1.0)


def _arc_weights(p: np.ndarray) -> np.ndarray:
    if len(p) < 2:
        return np.zeros(len(p))
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = float(step.sum())
    if total < 1e-6:
        return _time_weights(np.arange(len(p), dtype=np.float64))
    w = np.concatenate([[0.0], np.cumsum(step)]) / total
    w[-1] = 1.0
    return np.clip(w, 0.0, 1.0)


def _angle_weights(R: np.ndarray) -> np.ndarray:
    if len(R) < 2:
        return np.zeros(len(R))
    step = np.array(
        [math.degrees(float(np.linalg.norm(math3d.rot_log(R[i + 1] @ R[i].T)))) for i in range(len(R) - 1)]
    )
    total = float(step.sum())
    if total < 1e-3:
        return _time_weights(np.arange(len(R), dtype=np.float64))
    w = np.concatenate([[0.0], np.cumsum(step)]) / total
    w[-1] = 1.0
    return np.clip(w, 0.0, 1.0)


def build_weights(mode: str, poses: PoseSet, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame blend weights in [0, 1] for translation and for rotation."""
    if mode == "linear":
        w = _time_weights(seconds)
        return w, w
    if mode == "smooth":
        u = _time_weights(seconds)
        w = u * u * (3.0 - 2.0 * u)
        return w, w
    if mode == "motion":
        return _arc_weights(poses.p), _angle_weights(poses.R)
    raise ValueError(f"unknown closure mode {mode!r}")


def apply(poses: PoseSet, opts: ClosureOptions | None = None) -> tuple[PoseSet, ClosureInfo]:
    """Return a de-drifted copy of ``poses`` plus what was changed."""
    opts = opts or ClosureOptions()
    if len(poses) < 2:
        return poses, ClosureInfo(enabled=opts.enabled, mode=opts.mode, strength=opts.strength)

    seconds = poses.seconds
    w_p, w_r = build_weights(opts.mode, poses, seconds)
    strength = float(np.clip(opts.strength, 0.0, 1.0))

    dp = poses.p[-1] - poses.p[0]
    d_rot = poses.R[0] @ poses.R[-1].T
    rv = math3d.rot_log(d_rot)

    info = ClosureInfo(
        enabled=opts.enabled,
        mode=opts.mode,
        strength=strength,
        translation_error_m=float(np.linalg.norm(dp)),
        rotation_error_deg=math.degrees(float(np.linalg.norm(rv))),
        weight_translation=w_p,
        weight_rotation=w_r,
    )

    if not opts.enabled or strength <= 0.0:
        info.translation_error_after_m = info.translation_error_m
        info.rotation_error_after_deg = info.rotation_error_deg
        return poses, info

    out = poses.copy()
    out.source = f"{poses.source}+closure"
    shift = np.zeros(len(poses))
    rot_shift = np.zeros(len(poses))

    if opts.correct_translation:
        out.p = poses.p - (w_p * strength)[:, None] * dp
        shift = np.linalg.norm(out.p - poses.p, axis=1)
    if opts.correct_rotation:
        R_new = np.empty_like(poses.R)
        q_body = np.empty_like(poses.q_body_world)
        for i in range(len(poses)):
            delta = math3d.rot_exp(rv * (w_r[i] * strength))
            R_new[i] = delta @ poses.R[i]
            body = delta @ math3d.q_to_matrix(poses.q_body_world[i])
            q_body[i] = math3d.matrix_to_q(body)
            rot_shift[i] = math.degrees(float(np.linalg.norm(math3d.rot_log(delta))))
        out.R = R_new
        out.q_body_world = q_body

    info.max_shift_m = float(shift.max()) if len(shift) else 0.0
    info.mean_shift_m = float(shift.mean()) if len(shift) else 0.0
    info.max_rotation_shift_deg = float(rot_shift.max()) if len(rot_shift) else 0.0
    info.translation_error_after_m, info.rotation_error_after_deg = measure(out)
    info.applied = True
    return out, info


def plausibility(poses: PoseSet) -> tuple[bool, str]:
    """Does the 'first and last frame are the same viewpoint' prior look sane?

    This is advisory only: the user may know that the drift is real and still
    want the closure applied, so the UI shows the measured numbers either way.
    """
    t_err, r_err = measure(poses)
    path = poses.path_length()
    if len(poses) < 3 or path < 0.05:
        return False, "轨迹几乎没有位移，首尾先验没有意义"
    ratio = t_err / max(path, 1e-6)
    if t_err <= 0.25 * path + 0.15 and r_err <= 30.0:
        return True, "首尾误差 %.3f m（路径的 %.0f%%）、%.1f°" % (t_err, ratio * 100.0, r_err)
    return False, (
        "首尾误差 %.3f m（路径的 %.0f%%）、%.1f° —— 这段素材很可能不是闭环，"
        "强行闭合会把轨迹压缩，请确认后再启用" % (t_err, ratio * 100.0, r_err)
    )


def synthetic_loop(n: int = 200, radius: float = 2.0, drift=(0.8, -0.5, 0.15), rot_deg: float = 7.0) -> PoseSet:
    """A circle that should return to its start, plus a known drift.

    Used by the unit tests and by ``--selftest`` to check that a 100 % closure
    really lands the last frame on the first one.
    """
    th = np.linspace(0.0, 2.0 * np.pi, n)
    p = np.stack([radius * np.cos(th), radius * np.sin(th), 0.05 * np.sin(2 * th)], axis=1)
    p = p + np.outer(th / (2 * np.pi), np.asarray(drift, dtype=np.float64))
    forward = np.stack([-np.sin(th), np.cos(th), np.zeros_like(th)], axis=1)
    R = np.stack([math3d.look_at_rotation(f) for f in forward])
    dR = math3d.rot_exp(np.array([0.0, 0.0, math.radians(rot_deg)]))
    for i in range(n):
        R[i] = math3d.rot_exp(np.array([0.0, 0.0, math.radians(rot_deg) * th[i] / (2 * np.pi)])) @ R[i]
    q_body = np.stack([math3d.matrix_to_q(r) for r in R])
    t_ns = (np.arange(n) * 1e9 / 30.0).astype(np.float64)
    speed = np.full(n, float(radius * 2 * np.pi / (n / 30.0)))
    return PoseSet(t_ns=t_ns, R=R, p=p, q_body_world=q_body, speed=speed, source="synthetic")
