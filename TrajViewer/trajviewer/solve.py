"""Turning a PoseCamera session into per-frame camera poses.

Two pose sources are available:

``recorded``
    The fused orientation (``cam_qw..cam_qz``) and dead-reckoned position
    (``motion.csv``) written by the app.  This is what the phone believed and
    is kept for comparison, but it is only as good as the on-device filter.

``reintegrate`` (default)
    Re-solve the pose from the raw calibrated gyro/accelerometer streams with a
    corrected gravity-referenced complementary filter.  This is the path that
    fixes captures where the on-device filter diverged: the shipped
    ``OrientationFilter.correctTilt`` applies its world-frame correction with
    the wrong sign, which drives the estimate 180 degrees away from gravity
    whenever the phone is rotated at more than ~0.1 rad/s.  The error shows up
    as a persistent ``|linear acceleration| ~ 2 g`` and a trajectory that runs
    away by hundreds of metres in seconds.

The solved track is sampled at the hardware camera timestamps, so frame ``i``
of ``video.mp4`` gets exactly the pose that was active when the sensor was read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import math3d
from .capture import Capture, load_imu, load_motion, load_pose

GRAVITY = 9.80665


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class PoseSet:
    """Camera poses at video frame times.  ``R`` is world <- camera."""

    t_ns: np.ndarray
    R: np.ndarray
    p: np.ndarray
    q_body_world: np.ndarray
    speed: np.ndarray
    source: str
    notes: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.t_ns))

    @property
    def seconds(self) -> np.ndarray:
        return (self.t_ns - self.t_ns[0]) * 1e-9

    def path_length(self) -> float:
        if len(self.p) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.p, axis=0), axis=1).sum())

    def extent(self) -> float:
        if len(self.p) < 2:
            return 0.0
        return float(np.linalg.norm(self.p.max(axis=0) - self.p.min(axis=0)))

    def copy(self) -> "PoseSet":
        return PoseSet(
            t_ns=self.t_ns.copy(),
            R=self.R.copy(),
            p=self.p.copy(),
            q_body_world=self.q_body_world.copy(),
            speed=self.speed.copy(),
            source=self.source,
            notes=list(self.notes),
            diagnostics=dict(self.diagnostics),
        )


@dataclass
class SolveOptions:
    source: str = "auto"  # auto | reintegrate | recorded
    tau_s: float = 0.7
    use_zupt: bool = True
    init_window_s: float = 0.4
    prefer_recorded_attitude: bool = True
    gravity: float = GRAVITY
    # Zero-velocity detection.  Loose thresholds silently eat slow handheld
    # motion, so these are much tighter than the capture app's.
    still_gyro_rad_s: float = 0.05
    still_accel_m_s2: float = 0.12
    still_hold_ns: int = 600_000_000


# --------------------------------------------------------------------------- #
# Low level quaternion helpers (plain floats: the filter runs per sample)
# --------------------------------------------------------------------------- #
def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _qnorm(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _q_from_axis_angle(ax, ay, az, angle):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax, ay, az = ax / n, ay / n, az / n
    h = 0.5 * angle
    s = math.sin(h)
    return (math.cos(h), ax * s, ay * s, az * s)


def _qrotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _qrotate_inv(q, v):
    w, x, y, z = q
    return _qrotate((w, -x, -y, -z), v)


def _q_from_two(a, b):
    ax, ay, az = a
    bx, by, bz = b
    na = math.sqrt(ax * ax + ay * ay + az * az)
    nb = math.sqrt(bx * bx + by * by + bz * bz)
    if na < 1e-12 or nb < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax, ay, az = ax / na, ay / na, az / na
    bx, by, bz = bx / nb, by / nb, bz / nb
    d = ax * bx + ay * by + az * bz
    if d < -1.0 + 1e-9:
        helper = (1.0, 0.0, 0.0) if abs(ax) < 0.9 else (0.0, 1.0, 0.0)
        cx = ay * helper[2] - az * helper[1]
        cy = az * helper[0] - ax * helper[2]
        cz = ax * helper[1] - ay * helper[0]
        return _q_from_axis_angle(cx, cy, cz, math.pi)
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    s = math.sqrt(2.0 * (1.0 + d))
    return _qnorm((0.5 * s, cx / s, cy / s, cz / s))


# --------------------------------------------------------------------------- #
# The filter itself
# --------------------------------------------------------------------------- #
@dataclass
class FilterResult:
    t_ns: np.ndarray
    q: np.ndarray
    p: np.ndarray
    v: np.ndarray
    lin_accel_norm: np.ndarray
    stationary: np.ndarray
    zupt_events: int
    gyro_hz: float
    accel_hz: float
    bias_estimated: bool
    bias: np.ndarray


def _static_attitude(accel: np.ndarray, t_ns: np.ndarray, window_s: float, gravity: float):
    """Find the initial up axis from the first quiet accelerometer samples.

    Averaging a fixed time window would be wrong when the operator starts
    moving immediately, so the reference is the first plausible sample and only
    samples pointing the same way (within ~1.5 degrees) are averaged in.
    """
    if len(t_ns) == 0:
        return None
    t_end = t_ns[0] + int(window_s * 1e9)
    window = accel[t_ns <= t_end]
    if len(window) < 3:
        window = accel[: min(len(accel), 64)]
    mag = np.linalg.norm(window, axis=1)
    good = np.flatnonzero(np.abs(mag - gravity) < 0.5)
    if len(good) == 0:
        good = np.arange(len(window))
    reference = window[good[0]] / max(mag[good[0]], 1e-9)
    dirs = window[good] / np.maximum(mag[good][:, None], 1e-9)
    aligned = good[(dirs @ reference) > 0.9997]
    if len(aligned) == 0:
        aligned = good[:1]
    mean = window[aligned].mean(axis=0)
    if np.linalg.norm(mean) < 1e-6:
        return None
    return math3d.q_from_two_vectors(mean, np.array([0.0, 0.0, 1.0]))


def run_filter(
    t_ns: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    opts: SolveOptions,
    gyro_bias: np.ndarray,
    accel_bias: np.ndarray,
    accel_scale: np.ndarray,
    init_q: np.ndarray | None = None,
    progress=None,
) -> FilterResult:
    """Integrate orientation and (relative) translation over merged IMU samples.

    ``gyro`` and ``accel`` must already be sampled on ``t_ns`` (see
    :func:`merge_imu_streams`).
    """
    n = len(t_ns)
    q = (1.0, 0.0, 0.0, 0.0)
    if init_q is not None:
        q = tuple(float(c) for c in math3d.q_normalize(init_q))
    else:
        up = _static_attitude(accel, t_ns, opts.init_window_s, opts.gravity)
        if up is not None:
            q = tuple(float(c) for c in up)

    gb = tuple(float(x) for x in gyro_bias)
    ab = tuple(float(x) for x in accel_bias)
    asc = tuple(float(x) if abs(x) > 0.1 else 1.0 for x in accel_scale)

    G = opts.gravity
    tau = max(opts.tau_s, 1e-3)

    q_out = np.empty((n, 4))
    p_out = np.empty((n, 3))
    v_out = np.empty((n, 3))
    lin_norm = np.zeros(n)
    stationary_out = np.zeros(n, dtype=np.int8)

    pos = [0.0, 0.0, 0.0]
    vel = [0.0, 0.0, 0.0]
    prev_world = (0.0, 0.0, 0.0)
    last_t = 0
    still_since = 0
    stationary = False
    zupt_events = 0

    for k in range(n):
        t = int(t_ns[k])
        dt = 0.0 if last_t == 0 else min(max((t - last_t) * 1e-9, 0.0), 0.05)
        last_t = t

        gxk = gyro[k, 0] - gb[0]
        gyk = gyro[k, 1] - gb[1]
        gzk = gyro[k, 2] - gb[2]
        rate = math.sqrt(gxk * gxk + gyk * gyk + gzk * gzk)

        # --- gyro propagation: body-frame rates, right multiplication ---
        if dt > 0.0 and rate > 1e-9:
            q = _qnorm(_qmul(q, _q_from_axis_angle(gxk, gyk, gzk, rate * dt)))

        ax = (accel[k, 0] - ab[0]) / asc[0]
        ay = (accel[k, 1] - ab[1]) / asc[1]
        az = (accel[k, 2] - ab[2]) / asc[2]
        mag = math.sqrt(ax * ax + ay * ay + az * az)

        # --- gravity-referenced tilt correction (sign and gating both matter) ---
        # The accelerometer measures "up plus whatever the hand is doing".  A
        # filter that trusts it while the hand accelerates silently absorbs real
        # motion into tilt, so the correction is only applied when the specific
        # force is close to 1 g and the device is not spinning fast.
        if dt > 0.0 and mag > 1e-6 and rate < 1.5:
            weight = min(max(1.0 - abs(mag - G) / 0.6, 0.0), 1.0) ** 2
            if weight > 0.01:
                up_body = _qrotate_inv(q, (0.0, 0.0, 1.0))
                mx, my, mz = ax / mag, ay / mag, az / mag
                dot = up_body[0] * mx + up_body[1] * my + up_body[2] * mz
                dot = min(1.0, max(-1.0, dot))
                ang = math.acos(dot)
                if ang > 1e-6:
                    cx = up_body[1] * mz - up_body[2] * my
                    cy = up_body[2] * mx - up_body[0] * mz
                    cz = up_body[0] * my - up_body[1] * mx
                    cn = math.sqrt(cx * cx + cy * cy + cz * cz)
                    if cn > 1e-7:
                        # Axis in world coordinates, then a *negative* world-frame
                        # rotation moves the predicted up toward the measurement.
                        wx, wy, wz = _qrotate(q, (cx / cn, cy / cn, cz / cn))
                        gain = (1.0 - math.exp(-dt / tau)) * weight
                        q = _qnorm(_qmul(_q_from_axis_angle(wx, wy, wz, -ang * gain), q))

        gb_x, gb_y, gb_z = _qrotate_inv(q, (0.0, 0.0, G))
        lx, ly, lz = ax - gb_x, ay - gb_y, az - gb_z
        lnorm = math.sqrt(lx * lx + ly * ly + lz * lz)
        wx_, wy_, wz_ = _qrotate(q, (lx, ly, lz))

        # --- zero velocity update ---
        if opts.use_zupt:
            still = rate < opts.still_gyro_rad_s and lnorm < opts.still_accel_m_s2
            if still:
                if still_since == 0:
                    still_since = t
                elif not stationary and (t - still_since) > opts.still_hold_ns:
                    stationary = True
                    zupt_events += 1
            else:
                still_since = 0
                stationary = False
        else:
            stationary = False

        if stationary:
            vel = [0.0, 0.0, 0.0]
            prev_world = (0.0, 0.0, 0.0)
        elif dt > 0.0:
            vel[0] += 0.5 * (prev_world[0] + wx_) * dt
            vel[1] += 0.5 * (prev_world[1] + wy_) * dt
            vel[2] += 0.5 * (prev_world[2] + wz_) * dt
            pos[0] += vel[0] * dt + 0.5 * wx_ * dt * dt
            pos[1] += vel[1] * dt + 0.5 * wy_ * dt * dt
            pos[2] += vel[2] * dt + 0.5 * wz_ * dt * dt
            prev_world = (wx_, wy_, wz_)

        q_out[k] = q
        p_out[k] = pos
        v_out[k] = vel
        lin_norm[k] = lnorm
        stationary_out[k] = 1 if stationary else 0

        if progress is not None and (k & 8191) == 0:
            progress(k / max(n - 1, 1))

    return FilterResult(
        t_ns=t_ns,
        q=q_out,
        p=p_out,
        v=v_out,
        lin_accel_norm=lin_norm,
        stationary=stationary_out,
        zupt_events=zupt_events,
        gyro_hz=_rate_from_times(t_ns),
        accel_hz=_rate_from_times(t_ns),
        bias_estimated=False,
        bias=np.asarray(gyro_bias, dtype=np.float64),
    )


def _rate_from_times(t_ns: np.ndarray) -> float:
    if len(t_ns) < 2:
        return 0.0
    span = (t_ns[-1] - t_ns[0]) * 1e-9
    return float((len(t_ns) - 1) / span) if span > 0 else 0.0


def merge_imu_streams(cap: Capture) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate gyro and accelerometer onto a common sample grid.

    SensorHub delivers the two streams a few hundred microseconds apart.  Using
    the union of both timestamps keeps every original sample and lets the filter
    see the freshest accelerometer value at each gyro step.
    """
    if not cap.gyro or not cap.accel:
        raise ValueError("缺少 gyro.csv 或 accel.csv，无法重新解算")
    gt = cap.gyro["t_ns"]
    at = cap.accel["t_ns"]
    t = np.union1d(gt, at)
    t = t[(t >= max(gt[0], at[0])) & (t <= min(gt[-1], at[-1]))]
    g = np.stack([np.interp(t, gt, cap.gyro["values"][:, i]) for i in range(3)], axis=1)
    a = np.stack([np.interp(t, at, cap.accel["values"][:, i]) for i in range(3)], axis=1)
    return t, g, a


# --------------------------------------------------------------------------- #
# Recording quality assessment
# --------------------------------------------------------------------------- #
def assess_recorded_pose(cap: Capture) -> dict:
    """Is the pose stream the app wrote usable?"""
    load_pose(cap)
    out = {"available": True}
    lin = np.linalg.norm(cap.pose["lin_accel_body"], axis=1)
    out["lin_accel_mean"] = float(lin.mean())
    out["lin_accel_p95"] = float(np.percentile(lin, 95))
    out["gravity_norm_mean"] = float(np.linalg.norm(cap.pose["gravity_body"], axis=1).mean())

    load_motion(cap)
    if cap.motion:
        pos = cap.motion["position_world"]
        vel = cap.motion["velocity_world"]
        out["path_length_m"] = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
        out["max_speed_m_s"] = float(np.linalg.norm(vel, axis=1).max())
        out["zupt_events"] = float(cap.motion.get("zupt_events", 0.0))
        out["stationary_fraction"] = float(np.mean(cap.motion["stationary"] > 0.5))
        out["drifted"] = bool(out["lin_accel_mean"] > 1.5 * GRAVITY or out["max_speed_m_s"] > 25.0)
    else:
        out["drifted"] = bool(out["lin_accel_mean"] > 1.5 * GRAVITY)
        out["path_length_m"] = 0.0
        out["max_speed_m_s"] = 0.0
    out["diverged"] = out["drifted"]
    return out


# --------------------------------------------------------------------------- #
# Public solver
# --------------------------------------------------------------------------- #
def solve(cap: Capture, opts: SolveOptions | None = None, progress=None) -> PoseSet:
    opts = opts or SolveOptions()
    notes: list[str] = []
    diagnostics: dict = {}

    load_pose(cap)
    recorded = assess_recorded_pose(cap)
    diagnostics["recorded"] = recorded

    source = opts.source
    if source == "auto":
        source = "reintegrate" if cap.source.has("gyro.csv") else "recorded"
        if recorded["diverged"]:
            notes.append(
                "记录位姿流发散：线性加速度峰值 %.1f m/s²（≈%.1f g），路径 %.0f m。已改用重积分解算。"
                % (recorded["lin_accel_p95"], recorded["lin_accel_p95"] / GRAVITY, recorded["path_length_m"])
            )

    frame_t = cap.frames.t_ns.astype(np.float64)
    R_body_cam = cap.camera_from_body_rotation()
    calib = cap.calibration()

    if source == "recorded":
        q_cam = math3d.sample_quaternions(cap.pose["t_ns"].astype(np.float64), cap.pose["q_cam_world"], frame_t)
        R = np.stack([math3d.q_to_matrix(q) for q in q_cam])
        q_body = math3d.sample_quaternions(cap.pose["t_ns"].astype(np.float64), cap.pose["q_body_world"], frame_t)
        R_body = np.stack([math3d.q_to_matrix(q) for q in q_body])
        if cap.motion:
            p = math3d.sample_vectors(cap.motion["t_ns"].astype(np.float64), cap.motion["position_world"], frame_t)
        else:
            p = np.zeros((len(frame_t), 3))
        note = "使用手机记录的融合位姿（pose.csv / motion.csv）"
        if recorded["diverged"]:
            note += " — 注意：该流已发散"
        notes.append(note)
    else:
        load_imu(cap)
        t, g, a = merge_imu_streams(cap)
        init_q = None
        if opts.prefer_recorded_attitude and len(cap.pose["t_ns"]):
            # The attitude is still correct before the tilt loop diverges, and it
            # is better than a single accelerometer sample for a moving start.
            if recorded["lin_accel_mean"] < 1.5 * GRAVITY:
                init_q = cap.pose["q_body_world"][0]
        result = run_filter(
            t,
            g,
            a,
            opts,
            calib["gyro_bias"],
            calib["accel_bias"],
            calib["accel_scale"],
            init_q=init_q,
            progress=progress,
        )
        diagnostics["filter"] = {
            "gyro_hz": result.gyro_hz,
            "zupt_events": result.zupt_events,
            "lin_accel_mean": float(result.lin_accel_norm.mean()),
            "path_length_m": float(np.linalg.norm(np.diff(result.p, axis=0), axis=1).sum()),
            "max_speed_m_s": float(np.linalg.norm(result.v, axis=1).max()),
            "stationary_fraction": float(result.stationary.mean()),
        }
        q_body = math3d.sample_quaternions(t, result.q, frame_t)
        p = math3d.sample_vectors(t, result.p, frame_t)
        R_body = np.stack([math3d.q_to_matrix(q) for q in q_body])
        R = R_body @ R_body_cam
        notes.append("由原始 IMU 重积分解算（修正了重力补偿符号，ZUPT %d 次）" % result.zupt_events)
    if not calib["applied"]:
        notes.append("该采集未做传感器标定，零偏按系统值处理")

    # Camera centre: the metadata reference point is the IMU.  The lever arm is
    # zero on current app builds but honour it if a capture reports one.
    trans = np.asarray(cap.camera.get("pose_translation_m", [0, 0, 0]), dtype=np.float64)
    if np.linalg.norm(trans) > 1e-9:
        p = p + np.einsum("nij,j->ni", R_body, trans)

    speed = np.zeros(len(frame_t))
    if len(p) > 1:
        speed[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(frame_t) * 1e-9, 1e-9)
        speed[0] = speed[1]

    return PoseSet(
        t_ns=frame_t,
        R=R,
        p=p,
        q_body_world=q_body,
        speed=speed,
        source=source,
        notes=notes,
        diagnostics=diagnostics,
    )
