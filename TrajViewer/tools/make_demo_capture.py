"""Generate a synthetic PoseCamera capture that loops back to its start.

The point of the demo is to exercise the whole pipeline (metadata parsing, IMU
re-integration, loop closure, export) without a phone:

    python tools/make_demo_capture.py samples/demo_loop.zip
    python -m trajviewer samples/demo_loop.zip

The generated IMU contains small but realistic biases, so the dead-reckoned
trajectory does not quite close the loop; the coincident-endpoints prior then
has something to remove.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trajviewer import math3d  # noqa: E402

G = 9.80665


def build_trajectory(n: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """A handheld orbit around a 1.2 m table, starting and ending at rest.

    The operator holds still for a moment, walks a rounded rectangle while
    keeping the table in frame, and comes back to the exact starting pose --
    the situation the coincident-endpoints prior is meant for.
    """
    t = np.arange(n) / fps
    T = t[-1]
    rest = 1.2
    u = np.clip((t - rest) / max(T - 2 * rest, 1e-6), 0.0, 1.0)
    ease = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)  # smootherstep: zero speed at both ends
    theta = 2.0 * math.pi * ease

    a, b, e = 1.20, 0.92, 1.0
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x = a * np.sign(cos_t) * np.abs(cos_t) ** e
    y = b * np.sign(sin_t) * np.abs(sin_t) ** e
    p = np.stack([x, y, 0.08 * np.sin(2 * theta) + 0.04 * np.sin(3 * theta)], axis=1)

    center = np.array([0.0, 0.0, 0.12])
    R = []
    for i in range(n):
        look = center - p[i]
        base = math3d.look_at_rotation(look)
        roll = math.radians(5.0) * np.sin(2.0 * theta[i])
        R.append(math3d.rot_exp(np.array([0.0, 0.0, roll])) @ base)
    return p, np.asarray(R)


def build_imu(t: np.ndarray, p: np.ndarray, R: np.ndarray, gyro_bias, accel_bias):
    dt = float(t[1] - t[0])
    vel = np.gradient(p, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    n = len(t)
    gyro = np.zeros((n, 3))
    for i in range(1, n):
        dR = R[i] @ R[i - 1].T
        gyro[i] = R[i].T @ (math3d.rot_log(dR) / dt)
    gyro[0] = gyro[1]
    accel = np.einsum("nji,nj->ni", R, acc + np.array([0.0, 0.0, G]))
    return gyro, accel, acc, vel


def build_capture_bytes(n_frames=600, fps=30.0, imu_hz=200.0, seed=3, with_imu: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    duration = (n_frames - 1) / fps
    n_imu = int(round(duration * imu_hz)) + 1
    t_imu = np.arange(n_imu) / imu_hz

    # Build the motion at the IMU rate: sampling the trajectory at 30 fps and
    # interpolating would hand the filter a gyro that lags by half a frame, and
    # that alone is enough to fake a tilt error over a 20 second take.
    p_i, R_cam_disp = build_trajectory(n_imu, imu_hz)
    gyro_bias = np.array([0.0012, -0.0009, 0.0006])
    accel_bias = np.array([0.0045, -0.0035, 0.0055])

    # The IMU lives in the device (body) frame while the trajectory above is a
    # "natural" upright camera (x right, y down in the world).  The app's cam_q
    # is expressed in the *encoded raster* frame, i.e. that camera rolled by the
    # video's orientation hint, so convert before writing anything.
    cam_to_device = np.array([-0.70710678, 0.70710678, 0.0, 0.0])
    M = math3d.camera_roll(90)
    R_rast = np.einsum("nij,jk->nik", R_cam_disp, M.T)
    R_body_cam = math3d.q_to_matrix(np.array([0.0, -0.70710678, 0.70710678, 0.0]))
    R_body_i = np.einsum("nij,jk->nik", R_rast, R_body_cam)
    gyro_i, accel_i, acc_i, vel_i = build_imu(t_imu, p_i, R_body_i, gyro_bias, accel_bias)
    gyro_i = gyro_i + gyro_bias + rng.normal(scale=0.0012, size=gyro_i.shape)
    accel_i = accel_i + accel_bias + rng.normal(scale=0.015, size=accel_i.shape)

    base_ns = 4_500_000_000_000
    imu_ns = (t_imu * 1e9 + base_ns).astype(np.int64)
    frame_idx = np.clip(np.round(np.arange(n_frames) / fps * imu_hz).astype(int), 0, n_imu - 1)
    frame_ns = imu_ns[frame_idx]
    R_cam = R_rast[frame_idx]
    R_body = R_body_i[frame_idx]

    # Camera model: same 1920x1080 landscape raster + 90 degree display rotation
    # as the phone, so the export path is exercised too.
    q_body_i = np.stack([math3d.matrix_to_q(r) for r in R_body_i])
    q_cam_i = np.stack([math3d.matrix_to_q(r) for r in R_rast])

    # The app's dead-reckoned stream: truth plus a smooth drift, so "recorded"
    # stays plausible but is visibly not the whole story.
    drift = np.outer(t_imu / max(duration, 1e-9), np.array([0.35, -0.22, 0.08]))
    motion_p = p_i - p_i[0] + drift
    gravity_body = np.einsum("nji,nj->ni", R_body_i, np.tile([0.0, 0.0, G], (n_imu, 1)))
    lin_body = np.einsum("nji,nj->ni", R_body_i, acc_i)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        meta = {
            "schema_version": 1,
            "app": {"name": "PoseCamera", "version": "1.1.0"},
            "device": {
                "manufacturer": "Synthetic",
                "brand": "TrajViewer",
                "model": "DemoLoop",
                "android_release": "16",
                "sdk": 36,
                "package": "com.posecamera",
            },
            "started_at_epoch_ms": 1795837867209,
            "calibrated": True,
            "files": [{"name": "metadata.json", "bytes": 0}],
            "capture": {
                "id": "demo_loop",
                "duration_ns": int(duration * 1e9),
                "media_duration_ns": int(duration * 1e9),
                "video": {
                    "file": "video.mp4",
                    "width": 1920,
                    "height": 1080,
                    "fps": fps,
                    "codec": "video/avc",
                    "bitrate": 24000000,
                    "orientation_hint": 90,
                    "frames": n_frames,
                    "first_pts_us": int(base_ns / 1000),
                    "last_pts_us": int(frame_ns[-1] / 1000),
                    "duration_us": int(duration * 1e6),
                },
                "imu": {
                    "gyro_file": "gyro.csv" if with_imu else None,
                    "accel_file": "accel.csv" if with_imu else None,
                    "pose_file": "pose.csv",
                    "motion_file": "motion.csv",
                    "motion_samples": n_imu,
                    "zupt_events": 0 if with_imu else 2,
                    "gyro_samples": n_imu if with_imu else 0,
                    "accel_samples": n_imu if with_imu else 0,
                    "pose_samples": n_imu,
                    "gyro_hz": imu_hz if with_imu else 0.0,
                    "accel_hz": imu_hz if with_imu else 0.0,
                    "translation_model": "IMU dead reckoning with zero-velocity updates",
                    "translation_accuracy": "relative only",
                },
                "timebase": {
                    "clock": "elapsedRealtimeNanos (CLOCK_BOOTTIME)",
                    "camera_timestamp_source": "REALTIME",
                    "camera_imu_hardware_sync": True,
                    "session_gyro_bias_rad_s": gyro_bias.tolist(),
                    "auto_zero_applied": True,
                },
                "translation": {
                    "file": "motion.csv",
                    "frame": "world Z-up; yaw arbitrary at initialization; meters",
                },
                "camera": {
                    "camera_id": "0",
                    "sensor_orientation": 90,
                    "active_array": [0, 0, 4096, 3072],
                    "pixel_array": [4096, 3072],
                    "focal_length_mm": 5.56,
                    "intrinsic_calibration": [2829.09, 2827.12, 2101.31, 1384.48, 0],
                    "distortion": [0, 0, 0, 0, 0],
                    "pose_rotation_xyzw": cam_to_device.tolist(),
                    "pose_translation_m": [0, 0, 0],
                    "pose_reference": "PRIMARY_CAMERA",
                    "timestamp_source": "REALTIME",
                    "video_intrinsics": {
                        "width": 1920,
                        "height": 1080,
                        "fx": 1326.14,
                        "fy": 1325.21,
                        "cx": 984.99,
                        "cy": 468.97,
                        "skew": 0,
                        "distortion": [0, 0, 0, 0, 0],
                        "source": "camera_characteristics",
                        "crop_xywh": [0, 384, 4096, 2304],
                        "orientation_hint": 90,
                        "coordinate_note": "Intrinsics describe the unrotated encoded raster; apply orientation_hint for display.",
                    },
                },
            },
        }
        z.writestr("metadata.json", json.dumps(meta, indent=2, ensure_ascii=False))

        gyro_lines = ["timestamp_ns,gx_rad_s,gy_rad_s,gz_rad_s"]
        accel_lines = ["timestamp_ns,ax_m_s2,ay_m_s2,az_m_s2"]
        pose_lines = [
            "timestamp_ns,qw,qx,qy,qz,wx_rad_s,wy_rad_s,wz_rad_s,"
            "lin_ax_m_s2,lin_ay_m_s2,lin_az_m_s2,grav_x_m_s2,grav_y_m_s2,grav_z_m_s2,"
            "cam_qw,cam_qx,cam_qy,cam_qz"
        ]
        motion_lines = [
            "timestamp_ns,vx_world_m_s,vy_world_m_s,vz_world_m_s,"
            "px_world_m,py_world_m,pz_world_m,"
            "ax_world_m_s2,ay_world_m_s2,az_world_m_s2,stationary,confidence,zupt_events"
        ]
        for i in range(len(t_imu)):
            gyro_lines.append(
                "%d,%.7f,%.7f,%.7f" % (imu_ns[i], gyro_i[i, 0], gyro_i[i, 1], gyro_i[i, 2])
            )
            accel_lines.append(
                "%d,%.7f,%.7f,%.7f" % (imu_ns[i], accel_i[i, 0], accel_i[i, 1], accel_i[i, 2])
            )
            # pose.csv is sampled at the IMU rate, like the app does.
            b = q_body_i[i]
            c = q_cam_i[i]
            gb = gravity_body[i]
            lb = lin_body[i]
            pose_lines.append(
                "%d,%.7f,%.7f,%.7f,%.7f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f"
                % (
                    imu_ns[i],
                    b[0], b[1], b[2], b[3],
                    gyro_i[i, 0], gyro_i[i, 1], gyro_i[i, 2],
                    lb[0], lb[1], lb[2],
                    gb[0], gb[1], gb[2],
                    c[0], c[1], c[2], c[3],
                )
            )
            mp = motion_p[i]
            mv = vel_i[i]
            ma = acc_i[i]
            motion_lines.append(
                "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.2f,%d"
                % (imu_ns[i], mv[0], mv[1], mv[2], mp[0], mp[1], mp[2], ma[0], ma[1], ma[2], 0, 0.3, 4)
            )

        # IMU streams are optional: the shipped demo is pose-only so that the
        # viewer exercises the "recorded" path, while --with-imu produces a
        # capture that also drives the re-integration pipeline.
        if with_imu:
            z.writestr("gyro.csv", "\n".join(gyro_lines) + "\n")
            z.writestr("accel.csv", "\n".join(accel_lines) + "\n")
        z.writestr("pose.csv", "\n".join(pose_lines) + "\n")
        z.writestr("motion.csv", "\n".join(motion_lines) + "\n")
        z.writestr(
            "camera_frames.csv",
            "index,sensor_timestamp_ns,timestamp_estimated,exposure_ns,sensitivity,frame_duration_ns,"
            "focus_distance_diopters,rolling_shutter_skew_ns,ae_state,af_state\n"
            + "\n".join(
                "%d,%d,0,%d,%d,%d,2.9,%d,2,2"
                % (i + 1, frame_ns[i], int(1e7), 160, int(1e9 / fps), int(13_600_000))
                for i in range(n_frames)
            )
            + "\n",
        )
        z.writestr(
            "video_frames.csv",
            "index,codec_pts_ns,size_bytes,flags\n"
            + "\n".join(
                "%d,%d,%d,%d" % (i + 1, frame_ns[i], 250000 + i * 37, 1 if i % 60 == 0 else 0)
                for i in range(n_frames)
            )
            + "\n",
        )
        z.writestr(
            "sensor_events.txt",
            "# PoseCamera sensor session\n"
            "# clock: SystemClock.elapsedRealtimeNanos (CLOCK_BOOTTIME)\n"
            f"# start_ns={int(base_ns)}\n"
            "# gyro=lsm6dsv Gyroscope Non-wakeup vendor=STMicro minDelayUs=2223 maxRange=34.906036\n"
            "# accel=lsm6dsv Accelerometer Non-wakeup vendor=STMicro minDelayUs=2223 maxRange=156.9064\n"
            f"# additional_gyro_bias={gyro_bias[0]:.9f},{gyro_bias[1]:.9f},{gyro_bias[2]:.9f}\n"
            f"# applied_gyro_bias={gyro_bias[0]:.9f},{gyro_bias[1]:.9f},{gyro_bias[2]:.9f}\n"
            f"# accel_bias={accel_bias[0]:.9f},{accel_bias[1]:.9f},{accel_bias[2]:.9f} accel_scale=1.0,1.0,1.0\n"
            "# calibrated=true\n"
            f"# camera_to_device_xyzw={cam_to_device[0]},{cam_to_device[1]},{cam_to_device[2]},{cam_to_device[3]}\n"
            f"# stop_ns={int(imu_ns[-1])}\n",
        )

    data = buf.getvalue()
    print(
        f"{n_frames} frames, {len(t_imu)} IMU samples, {len(data) / 1024:.0f} KiB",
        file=sys.stderr,
    )
    return data


def write_capture(path: Path, **kwargs) -> None:
    data = build_capture_bytes(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成一个合成闭环采集包，用于演示与测试")
    parser.add_argument("output", nargs="?", default="samples/demo_loop.zip")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--imu-hz", type=float, default=200.0)
    parser.add_argument("--stdout-b64", action="store_true", help="把 zip 以 base64 打到 stdout（供无写权限环境使用）")
    parser.add_argument("--with-imu", action="store_true", help="同时写入合成 gyro/accel，用于测试重积分")
    args = parser.parse_args(argv)
    data = build_capture_bytes(args.frames, args.fps, args.imu_hz, with_imu=args.with_imu)
    if args.stdout_b64:
        import base64

        print(base64.b64encode(data).decode("ascii"))
        return 0
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
