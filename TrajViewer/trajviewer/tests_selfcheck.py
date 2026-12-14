"""Self checks: run with ``python -m trajviewer --selftest``.

They are deliberately dependency-free (no pytest), because the tool ships to
machines that only have numpy + Pillow.

The synthetic IMU test is also the regression test for the on-device bug that
motivated this tool: with the tilt correction sign flipped, the filter diverges
by 180 degrees as soon as the phone is rolled, which produces the 2 g linear
acceleration and the hundreds-of-metres trajectory seen in affected captures.
"""

from __future__ import annotations

import math

import numpy as np

from . import closure, math3d
from .solve import SolveOptions, run_filter


def _ok(name: str, condition: bool, detail: str = "") -> tuple[bool, str]:
    return bool(condition), f"{'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else "")


def test_quaternions() -> list[tuple[bool, str]]:
    out = []
    rng = np.random.default_rng(7)
    q = math3d.q_normalize(rng.normal(size=4))
    m = math3d.q_to_matrix(q)
    out.append(_ok("q <-> matrix", math3d.q_angle(q, math3d.matrix_to_q(m)) < 1e-9))
    v = rng.normal(size=3)
    out.append(_ok("rotate matches matrix", np.allclose(math3d.q_rotate(q, v), m @ v, atol=1e-12)))
    rv = np.array([0.3, -0.5, 0.8])
    out.append(_ok("rot exp/log", np.allclose(math3d.rot_log(math3d.rot_exp(rv)), rv, atol=1e-12)))
    a = math3d.q_from_two_vectors(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    out.append(_ok("two-vector rotation", np.allclose(math3d.q_rotate(a, [0, 0, 1.0]), [1.0, 0, 0], atol=1e-12)))
    q1 = math3d.q_from_axis_angle(np.array([0, 0, 1.0]), 0.2)
    q2 = math3d.q_from_axis_angle(np.array([0, 0, 1.0]), 1.4)
    mid = math3d.q_slerp(q1, q2, 0.5)
    ang = math.degrees(math3d.q_angle(q1, mid))
    out.append(_ok("slerp half angle", abs(ang - 34.377) < 0.05, f"{ang:.3f} deg"))
    # A 90 degree display rotation must keep the principal point sane.
    intr = {"width": 1920, "height": 1080, "fx": 1000.0, "fy": 900.0, "cx": 960.0, "cy": 540.0}
    disp = math3d.rotate_intrinsics(intr, 90)
    out.append(
        _ok(
            "rotate intrinsics 90",
            disp["width"] == 1080 and disp["height"] == 1920 and abs(disp["cx"] - 540.0) < 1e-9,
            f"{disp['width']}x{disp['height']} cx={disp['cx']:.0f}",
        )
    )
    M = math3d.camera_roll(90)
    out.append(_ok("camera roll orthonormal", np.allclose(M @ M.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(M) - 1) < 1e-12))
    return out


def _synthetic_imu(duration=10.0, rate=200.0, radius=0.6, turns=1.0, roll_deg=35.0, rest_s=0.6) -> dict:
    """A smooth elliptical walk with a sinusoidal roll, sampled as an IMU would.

    The take starts with ``rest_s`` seconds of stillness, exactly like the
    app's pre-roll, so the initial attitude is observable.
    """
    dt = 1.0 / rate
    n_rest = int(rest_s * rate)
    n = int(duration * rate)
    t = np.arange(n) * dt
    w = 2.0 * math.pi * turns / duration
    # Position: ellipse, so the accelerometer is not trivially zero.
    p = np.stack([radius * np.cos(w * t), 0.7 * radius * np.sin(2 * w * t), 0.03 * np.sin(3 * w * t)], axis=1)
    p -= p[0]
    vel = np.gradient(p, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    yaw = w * t
    roll = math.radians(roll_deg) * np.sin(0.7 * w * t)
    q = []
    R_list = []
    for i in range(n):
        Rz = math3d.rot_exp(np.array([0.0, 0.0, yaw[i]]))
        Rx = math3d.rot_exp(np.array([roll[i], 0.0, 0.0]))
        R = Rz @ Rx
        R_list.append(R)
        q.append(math3d.matrix_to_q(R))
    q = np.asarray(q)
    R_list = np.asarray(R_list)

    gyro_body = np.zeros((n, 3))
    for i in range(1, n):
        dR = R_list[i] @ R_list[i - 1].T
        rv = math3d.rot_log(dR) / dt
        gyro_body[i] = R_list[i].T @ rv
    gyro_body[0] = gyro_body[1]

    g = np.array([0.0, 0.0, 9.80665])
    # Specific force in the body frame: R^T (a_world + g_up).
    accel_body = np.einsum("nji,nj->ni", R_list, acc + g)

    if n_rest:
        q = np.vstack([np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]]), n_rest, axis=0), q])
        p = np.vstack([np.zeros((n_rest, 3)), p])
        gyro_body = np.vstack([np.zeros((n_rest, 3)), gyro_body])
        accel_body = np.vstack([np.repeat(g[None, :], n_rest, axis=0), accel_body])
    total = len(p)
    return {
        "t_ns": (np.arange(total) / rate * 1e9).astype(np.float64),
        "gyro": gyro_body,
        "accel": accel_body,
        "q": q,
        "p": p,
        "R": R_list,
        "rest": n_rest,
    }


def _synthetic_rotation_only(duration=6.0, rate=200.0, spin=1.4, roll_deg=120.0, rest_s=0.5) -> dict:
    """Phone held in place and rotated hard: zero true acceleration.

    This is the scenario that broke the shipped filter.  With the tilt sign
    flipped, the attitude runs 180 degrees away from gravity and the linear
    acceleration sits at ~2 g; with the correct sign it stays at zero.
    """
    dt = 1.0 / rate
    n_rest = int(rest_s * rate)
    n = int(duration * rate)
    t = np.arange(n) * dt
    q = []
    R_list = []
    for i in range(n):
        Rz = math3d.rot_exp(np.array([0.0, 0.0, 0.6 * spin * t[i]]))
        Rx = math3d.rot_exp(np.array([math.radians(roll_deg) * math.sin(spin * t[i]), 0.0, 0.0]))
        R = Rz @ Rx
        R_list.append(R)
        q.append(math3d.matrix_to_q(R))
    q = np.asarray(q)
    R_list = np.asarray(R_list)
    gyro = np.zeros((n, 3))
    for i in range(1, n):
        gyro[i] = R_list[i].T @ (math3d.rot_log(R_list[i] @ R_list[i - 1].T) / dt)
    gyro[0] = gyro[1]
    g = np.array([0.0, 0.0, 9.80665])
    accel = np.einsum("nji,nj->ni", R_list, np.tile(g, (n, 1)))
    if n_rest:
        q = np.vstack([np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]]), n_rest, axis=0), q])
        gyro = np.vstack([np.zeros((n_rest, 3)), gyro])
        accel = np.vstack([np.tile(g, (n_rest, 1)), accel])
    return {
        "t_ns": (np.arange(len(q)) / rate * 1e9).astype(np.float64),
        "gyro": gyro,
        "accel": accel,
        "q": q,
        "p": np.zeros((len(q), 3)),
        "rest": n_rest,
    }


def test_solver() -> list[tuple[bool, str]]:
    out = []
    sim = _synthetic_imu(duration=10.0, rate=200.0, radius=0.6, turns=1.0, roll_deg=35.0)
    opts = SolveOptions(use_zupt=False, prefer_recorded_attitude=False, tau_s=0.55)
    result = run_filter(
        sim["t_ns"],
        sim["gyro"],
        sim["accel"],
        opts,
        gyro_bias=np.zeros(3),
        accel_bias=np.zeros(3),
        accel_scale=np.ones(3),
    )
    ang_err = [math.degrees(math3d.q_angle(result.q[i], sim["q"][i])) for i in range(len(result.q))]
    pos_err = np.linalg.norm(result.p - sim["p"], axis=1)
    path = float(np.linalg.norm(np.diff(sim["p"], axis=0), axis=1).sum())
    out.append(_ok("attitude tracks truth", max(ang_err) < 6.0, f"max {max(ang_err):.2f} deg"))
    out.append(_ok("translation tracks truth", pos_err[-1] < 0.25 * path + 0.2, f"end {pos_err[-1] * 100:.0f} cm of {path:.1f} m"))
    out.append(
        _ok(
            "linear acceleration sane",
            float(np.median(result.lin_accel_norm)) < 1.0,
            f"median {np.median(result.lin_accel_norm):.2f} m/s2",
        )
    )

    # Rotation in place: the exact scenario the on-device filter failed.
    spin = _synthetic_rotation_only()
    res2 = run_filter(
        spin["t_ns"],
        spin["gyro"],
        spin["accel"],
        opts,
        gyro_bias=np.zeros(3),
        accel_bias=np.zeros(3),
        accel_scale=np.ones(3),
    )
    ang2 = [math.degrees(math3d.q_angle(res2.q[i], spin["q"][i])) for i in range(len(res2.q))]
    lin2 = float(np.median(res2.lin_accel_norm[spin["rest"] :]))
    out.append(_ok("rotation-only attitude survives", max(ang2) < 8.0, f"max {max(ang2):.2f} deg"))
    out.append(_ok("no 2 g gravity leak", lin2 < 0.8, f"median |a_lin| {lin2:.2f} m/s2"))
    return out


def test_closure() -> list[tuple[bool, str]]:
    out = []
    poses = closure.synthetic_loop(240, radius=2.0, drift=(0.6, -0.4, 0.2), rot_deg=9.0)
    t_before, r_before = closure.measure(poses)
    corrected, info = closure.apply(poses, closure.ClosureOptions(mode="motion", strength=1.0))
    t_after, r_after = closure.measure(corrected)
    out.append(_ok("closure zeroes translation", t_after < 1e-6, f"{t_before:.3f} -> {t_after:.2e} m"))
    out.append(_ok("closure zeroes rotation", r_after < 1e-6, f"{r_before:.2f} -> {r_after:.2e} deg"))
    out.append(
        _ok(
            "closure keeps the start pinned",
            np.linalg.norm(corrected.p[0] - poses.p[0]) < 1e-9,
            "",
        )
    )
    out.append(_ok("weights monotone", bool(np.all(np.diff(info.weight_translation) >= -1e-12))))

    half, info_half = closure.apply(poses, closure.ClosureOptions(mode="linear", strength=0.5))
    t_half, r_half = closure.measure(half)
    out.append(
        _ok(
            "strength scales the correction",
            abs(t_half - 0.5 * t_before) < 1e-6 and abs(r_half - 0.5 * r_before) < 1e-6,
            f"{t_half:.3f} m vs {0.5 * t_before:.3f}",
        )
    )
    # An almost-straight path must not explode when weights are arc based.
    line = closure.synthetic_loop(120, radius=0.02, drift=(1.0, 0.05, 0.0))
    fixed, _ = closure.apply(line, closure.ClosureOptions(mode="motion"))
    out.append(_ok("degenerate path stable", np.all(np.isfinite(fixed.p)) and np.all(fixed.p.std(axis=0) < 2.0)))
    return out


def test_plausibility() -> list[tuple[bool, str]]:
    loop = closure.synthetic_loop(200, radius=2.0, drift=(0.02, 0.0, 0.0))
    straight = closure.synthetic_loop(200, radius=0.001, drift=(2.0, 0.0, 0.0))
    ok_loop, _ = closure.plausibility(loop)
    ok_straight, reason = closure.plausibility(straight)
    return [
        _ok("loop prior accepted", ok_loop),
        _ok("non-loop rejected", not ok_straight, reason[:40]),
    ]


def main() -> int:
    groups = [
        ("数学", test_quaternions),
        ("IMU 解算", test_solver),
        ("闭环", test_closure),
        ("先验判据", test_plausibility),
    ]
    failures = 0
    for title, fn in groups:
        print(f"\n[{title}]")
        for good, line in fn():
            print("  " + line)
            failures += 0 if good else 1
    print()
    if failures:
        print(f"失败 {failures} 项")
        return 1
    print("全部通过")
    return 0
