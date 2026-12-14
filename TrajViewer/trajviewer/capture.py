"""Reading a PoseCamera capture session from a folder or a .zip archive.

The Android capture app writes one folder per take:

    metadata.json        session bookkeeping, calibration snapshot, camera model
    pose.csv             fused orientation + camera orientation at gyro rate
    motion.csv           dead-reckoned world position/velocity/acceleration
    camera_frames.csv    hardware (CLOCK_BOOTTIME) timestamp per encoded frame
    video_frames.csv     muxer PTS per encoded frame
    gyro.csv             Android-calibrated gyroscope samples
    accel.csv            Android-calibrated accelerometer samples
    sensor_events.txt    header comments with the exact biases that were applied
    video.mp4            the H.264 stream

Everything is loaded lazily: a 10 minute take is ~250k IMU rows and there is no
reason to pay for them when only the trajectory preview is needed.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Raw container access (folder or zip)
# --------------------------------------------------------------------------- #
class SessionSource:
    """Uniform access to the files of one capture."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._zip: Optional[zipfile.ZipFile] = None
        self._prefix = ""
        self._listing: list[str] = []
        if self.path.is_dir():
            self._kind = "dir"
            self._listing = [p.name for p in self.path.iterdir() if p.is_file()]
        elif self.path.suffix.lower() in {".zip"}:
            self._kind = "zip"
            self._zip = zipfile.ZipFile(self.path)
            names = [n for n in self._zip.namelist() if not n.endswith("/")]
            self._listing = names
            markers = [n for n in names if n.rsplit("/", 1)[-1] == "metadata.json"]
            if not markers:
                raise ValueError(f"{self.path.name} 中没有 metadata.json")
            # Prefer the shallowest metadata.json (the session root).
            markers.sort(key=lambda n: n.count("/"))
            self._prefix = markers[0][: -len("metadata.json")]
        else:
            raise ValueError(f"不支持的输入：{self.path}（需要文件夹或 .zip）")

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def name(self) -> str:
        if self._kind == "zip":
            return self.path.stem
        return self.path.name

    def names(self) -> list[str]:
        out = []
        for n in self._listing:
            if self._kind == "zip" and not n.startswith(self._prefix):
                continue
            out.append(n[len(self._prefix):] if self._kind == "zip" else n)
        return out

    def has(self, name: str) -> bool:
        return name in set(self.names())

    def open_binary(self, name: str) -> io.BufferedIOBase:
        if self._kind == "zip":
            assert self._zip is not None
            return self._zip.open(self._prefix + name)
        return open(self.path / name, "rb")

    def read_text(self, name: str) -> str:
        with self.open_binary(name) as f:
            return f.read().decode("utf-8", errors="replace")

    def read_json(self, name: str) -> dict:
        return json.loads(self.read_text(name))

    def file_sizes(self) -> dict[str, int]:
        sizes = {}
        for n in self.names():
            if self._kind == "zip":
                assert self._zip is not None
                sizes[n] = self._zip.getinfo(self._prefix + n).file_size
            else:
                sizes[n] = (self.path / n).stat().st_size
        return sizes

    def video_path(self) -> Optional[Path]:
        """Path to the mp4, extracting it once if the source is a zip."""
        if not self.has("video.mp4"):
            return None
        if self._kind == "dir":
            return self.path / "video.mp4"
        raise RuntimeError("zip 输入不直接暴露 video.mp4，请使用 export.extract_video()")

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #
def read_csv(source: SessionSource, name: str) -> tuple[list[str], np.ndarray]:
    if not source.has(name):
        return [], np.zeros((0, 0))
    text = source.read_text(name)
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return [], np.zeros((0, 0))
    header = [h.strip() for h in header]
    rows = [row for row in reader if row and any(c.strip() for c in row)]
    if not rows:
        return header, np.zeros((0, len(header)))
    width = min(len(header), min(len(r) for r in rows))
    arr = np.array(rows, dtype=np.float64)
    return header[:width], arr[:, :width]


def _column(header: list[str], arr: np.ndarray, name: str, default: float = 0.0) -> np.ndarray:
    if name in header and arr.size:
        return arr[:, header.index(name)]
    return np.full(arr.shape[0], default)


def parse_sensor_events(text: str) -> dict:
    """Parse the ``# key=value`` header written by ImuRecorder."""
    import re

    out: dict = {"gyro_name": "", "accel_name": "", "calibrated": None}
    pair_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
    float_keys = {
        "additional_gyro_bias",
        "applied_gyro_bias",
        "accel_bias",
        "accel_scale",
        "camera_to_device_xyzw",
        "auto_zero_std_rad_s",
        "session_gyro_bias_rad_s",
    }
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("#"):
            continue
        body = line[1:].strip()
        if "=" not in body:
            continue
        # The sensor lines embed their attributes: "gyro=<name> vendor=...".
        head = body.split("=", 1)[0].strip()
        if head in {"gyro", "accel"}:
            rest = body.split("=", 1)[1]
            first_attr = re.search(r"\s+[A-Za-z_][A-Za-z0-9_]*=", rest)
            name = rest[: first_attr.start()].strip() if first_attr else rest.strip()
            meta = {k: v for k, v in pair_re.findall(rest)}
            out[f"{head}_name"] = name
            out[f"{head}_meta"] = meta
            continue
        for key, value in pair_re.findall(body):
            if key in float_keys and "," in value:
                try:
                    out[key] = np.array([float(v) for v in value.split(",")], dtype=np.float64)
                    continue
                except ValueError:
                    pass
            if key == "calibrated":
                out[key] = value.lower() == "true"
            elif key.endswith("_ns"):
                try:
                    out[key] = int(value)
                except ValueError:
                    out[key] = value
            else:
                out[key] = value
    return out


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class FrameTable:
    """One row per encoded video frame."""

    index: np.ndarray
    t_ns: np.ndarray  # CLOCK_BOOTTIME nanoseconds (hardware synced to the IMU)
    exposure_ns: np.ndarray
    frame_duration_ns: np.ndarray
    video_pts_ns: np.ndarray  # muxer clock, offset from t_ns by a constant
    video_bytes: np.ndarray
    video_flags: np.ndarray

    def __len__(self) -> int:
        return int(self.t_ns.size)

    def relative_seconds(self) -> np.ndarray:
        return (self.t_ns - self.t_ns[0]) * 1e-9


@dataclass
class Capture:
    source: SessionSource
    meta: dict
    frames: FrameTable
    pose: dict = field(default_factory=dict)
    motion: dict = field(default_factory=dict)
    gyro: dict = field(default_factory=dict)
    accel: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    # -- convenience metadata ------------------------------------------------
    @property
    def duration_s(self) -> float:
        if len(self.frames):
            return float((self.frames.t_ns[-1] - self.frames.t_ns[0]) * 1e-9)
        cap = self.meta.get("capture", {})
        return float(cap.get("media_duration_ns", 0)) * 1e-9

    @property
    def fps(self) -> float:
        cap = self.meta.get("capture", {})
        fps = float(cap.get("video", {}).get("fps", 0) or 0)
        if fps <= 0 and len(self.frames) > 1:
            dt = np.median(np.diff(self.frames.t_ns)) * 1e-9
            fps = 1.0 / dt if dt > 0 else 30.0
        return fps or 30.0

    @property
    def device_label(self) -> str:
        dev = self.meta.get("device", {})
        model = dev.get("model", "?")
        brand = dev.get("brand", "")
        bits = [b for b in (brand, model) if b]
        return " ".join(bits) if bits else "未知设备"

    @property
    def camera(self) -> dict:
        return self.meta.get("capture", {}).get("camera", {})

    @property
    def sensor_orientation(self) -> int:
        return int(self.camera.get("sensor_orientation", 0) or 0)

    @property
    def orientation_hint(self) -> int:
        hint = self.camera.get("video_intrinsics", {}).get("orientation_hint")
        if hint is None:
            hint = self.camera.get("orientation_hint", self.sensor_orientation)
        return int(hint or 0)

    def raster_intrinsics(self) -> dict:
        cam = self.camera
        vi = cam.get("video_intrinsics")
        if vi and vi.get("fx"):
            return {
                "width": int(vi.get("width", 1920)),
                "height": int(vi.get("height", 1080)),
                "fx": float(vi["fx"]),
                "fy": float(vi["fy"]),
                "cx": float(vi["cx"]),
                "cy": float(vi["cy"]),
                "distortion": list(vi.get("distortion", [0, 0, 0, 0, 0])),
            }
        # Fallback: scale the full-sensor calibration to the video raster.
        width = int(self.meta.get("capture", {}).get("video", {}).get("width", 1920))
        height = int(self.meta.get("capture", {}).get("video", {}).get("height", 1080))
        cal = cam.get("intrinsic_calibration") or []
        if len(cal) >= 4 and cal[0]:
            aa = cam.get("active_array", [0, 0, width, height])
            scale = width / float(aa[2])
            return {
                "width": width,
                "height": height,
                "fx": float(cal[0]) * scale,
                "fy": float(cal[1]) * scale,
                "cx": float(cal[2]) * scale,
                "cy": float(cal[3]) * scale,
                "distortion": list(cam.get("distortion", [0, 0, 0, 0, 0])),
            }
        f = 0.9 * width
        return {"width": width, "height": height, "fx": f, "fy": f, "cx": width / 2.0, "cy": height / 2.0, "distortion": [0] * 5}

    def camera_from_body_rotation(self) -> np.ndarray:
        """R_body_from_cam (camera axes -> device axes), from the metadata."""
        q = self.camera.get("pose_rotation_xyzw")
        if q is None:
            q = self.events.get("camera_to_device_xyzw")
        if q is None or len(q) < 4:
            return np.eye(3)
        from .math3d import q_to_matrix

        # Both sources store the quaternion as (x, y, z, w).
        q = np.asarray(q, dtype=np.float64)
        return q_to_matrix(np.array([q[3], q[0], q[1], q[2]]))

    def calibration(self) -> dict:
        snap = self.meta.get("capture", {}).get("calibration_snapshot", {}) or {}
        gyro_bias = self.events.get("applied_gyro_bias")
        if gyro_bias is None:
            gyro_bias = np.zeros(3)
        accel_bias = self.events.get("accel_bias")
        if accel_bias is None:
            accel_bias = np.asarray(snap.get("accel_bias_m_s2", [0, 0, 0]), dtype=np.float64)
        accel_scale = self.events.get("accel_scale")
        if accel_scale is None:
            accel_scale = np.asarray(snap.get("accel_scale", [1, 1, 1]), dtype=np.float64)
        return {
            "applied": bool(self.events.get("calibrated", snap.get("available", False))),
            "gyro_bias": np.asarray(gyro_bias, dtype=np.float64),
            "accel_bias": np.asarray(accel_bias, dtype=np.float64),
            "accel_scale": np.asarray(accel_scale, dtype=np.float64),
            "session_gyro_bias": np.asarray(
                self.meta.get("capture", {}).get("timebase", {}).get("session_gyro_bias_rad_s", [0, 0, 0]),
                dtype=np.float64,
            ),
            "auto_zero_applied": bool(
                self.meta.get("capture", {}).get("timebase", {}).get("auto_zero_applied", False)
            ),
            "snapshot": snap,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_capture(path: str | Path, lazy: bool = True) -> Capture:
    source = SessionSource(path)
    warnings: list[str] = []
    meta = source.read_json("metadata.json")

    # --- frames ---------------------------------------------------------
    cf_head, cf = read_csv(source, "camera_frames.csv")
    vf_head, vf = read_csv(source, "video_frames.csv")
    if cf.size == 0 and vf.size == 0:
        raise ValueError("缺少 camera_frames.csv 与 video_frames.csv，无法确定帧时间")

    if cf.size:
        t_ns = _column(cf_head, cf, "sensor_timestamp_ns")
        index = _column(cf_head, cf, "index", 0.0)
    else:
        warnings.append("缺少 camera_frames.csv，帧时间退化为媒体时间（无 IMU 硬件同步）")
        t_ns = _column(vf_head, vf, "codec_pts_ns")
        index = _column(vf_head, vf, "index", 0.0)

    n = min(len(t_ns), len(vf)) if vf.size else len(t_ns)
    t_ns = t_ns[:n]
    index = index[:n] if index.size else np.arange(1, n + 1, dtype=np.float64)

    if vf.size:
        n = min(n, len(vf))
        vpts = _column(vf_head, vf, "codec_pts_ns")[:n]
        vbytes = _column(vf_head, vf, "size_bytes")[:n]
        vflags = _column(vf_head, vf, "flags")[:n]
    else:
        vpts = np.zeros(n)
        vbytes = np.zeros(n)
        vflags = np.zeros(n)
    t_ns = t_ns[:n]
    index = index[:n]

    exposure = _column(cf_head, cf, "exposure_ns")[:n] if cf.size else np.zeros(n)
    fdur = _column(cf_head, cf, "frame_duration_ns")[:n] if cf.size else np.full(n, 1e9 / 30.0)

    frames = FrameTable(index=index, t_ns=t_ns, exposure_ns=exposure, frame_duration_ns=fdur, video_pts_ns=vpts, video_bytes=vbytes, video_flags=vflags)

    cap = Capture(source=source, meta=meta, frames=frames, warnings=warnings)

    # --- events / calibration ------------------------------------------
    if source.has("sensor_events.txt"):
        cap.events = parse_sensor_events(source.read_text("sensor_events.txt"))
    if not source.has("pose.csv"):
        raise ValueError("缺少 pose.csv：这不是一个完整的 PoseCamera 采集包")

    if not lazy:
        load_imu(cap)
        load_pose(cap)
        load_motion(cap)

    # Sanity: frames must be ordered.
    if len(frames) > 1 and np.any(np.diff(frames.t_ns) <= 0):
        warnings.append("帧时间戳非单调递增；已按文件顺序处理")
    return cap


def load_pose(cap: Capture) -> None:
    header, arr = read_csv(cap.source, "pose.csv")
    if arr.size == 0:
        raise ValueError("pose.csv 为空")
    cap.pose = {
        "t_ns": _column(header, arr, "timestamp_ns"),
        "q_body_world": np.stack(
            [_column(header, arr, c) for c in ("qw", "qx", "qy", "qz")], axis=1
        ),
        "q_cam_world": np.stack(
            [_column(header, arr, c) for c in ("cam_qw", "cam_qx", "cam_qy", "cam_qz")], axis=1
        ),
        "gyro_body": np.stack([_column(header, arr, c) for c in ("wx_rad_s", "wy_rad_s", "wz_rad_s")], axis=1),
        "lin_accel_body": np.stack(
            [_column(header, arr, c) for c in ("lin_ax_m_s2", "lin_ay_m_s2", "lin_az_m_s2")], axis=1
        ),
        "gravity_body": np.stack(
            [_column(header, arr, c) for c in ("grav_x_m_s2", "grav_y_m_s2", "grav_z_m_s2")], axis=1
        ),
    }


def load_motion(cap: Capture) -> None:
    header, arr = read_csv(cap.source, "motion.csv")
    if arr.size == 0:
        cap.motion = {}
        return
    cap.motion = {
        "t_ns": _column(header, arr, "timestamp_ns"),
        "velocity_world": np.stack([_column(header, arr, c) for c in ("vx_world_m_s", "vy_world_m_s", "vz_world_m_s")], axis=1),
        "position_world": np.stack([_column(header, arr, c) for c in ("px_world_m", "py_world_m", "pz_world_m")], axis=1),
        "accel_world": np.stack([_column(header, arr, c) for c in ("ax_world_m_s2", "ay_world_m_s2", "az_world_m_s2")], axis=1),
        "stationary": _column(header, arr, "stationary"),
        "confidence": _column(header, arr, "confidence"),
        "zupt_events": float(arr[-1, header.index("zupt_events")]) if "zupt_events" in header else 0.0,
    }


def load_imu(cap: Capture) -> None:
    gh, g = read_csv(cap.source, "gyro.csv")
    ah, a = read_csv(cap.source, "accel.csv")
    if g.size:
        cap.gyro = {
            "t_ns": _column(gh, g, "timestamp_ns"),
            "values": np.stack([_column(gh, g, c) for c in ("gx_rad_s", "gy_rad_s", "gz_rad_s")], axis=1),
        }
    if a.size:
        cap.accel = {
            "t_ns": _column(ah, a, "timestamp_ns"),
            "values": np.stack([_column(ah, a, c) for c in ("ax_m_s2", "ay_m_s2", "az_m_s2")], axis=1),
        }


def frame_video_pairs(cap: Capture) -> dict:
    """Diagnostics about the camera-frame <-> video-PTS pairing."""
    cf = cap.frames.t_ns
    vf = cap.frames.video_pts_ns
    if len(cf) == 0 or len(vf) == 0 or not np.any(vf):
        return {"available": False}
    offset = vf - cf
    return {
        "available": True,
        "offset_ns": float(np.median(offset)),
        "offset_spread_ns": float(np.max(offset) - np.min(offset)),
        "offset_jitter_ns": float(np.std(np.diff(offset))) if len(offset) > 2 else 0.0,
    }
