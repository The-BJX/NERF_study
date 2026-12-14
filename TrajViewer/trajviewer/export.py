"""Export solved camera poses for NeRF training.

Two artefacts are written:

``transforms.json``
    nerfstudio / instant-ngp style.  ``transform_matrix`` is camera-to-world in
    the OpenGL convention (x right, y up, z backwards) because that is what
    those loaders expect; intrinsics describe the *displayed* image size, i.e.
    after the video's rotation metadata has been applied.

``poses.csv``
    A flat table of the same poses in the tool's own convention (world Z up,
    camera x right / y down / z forward) for inspection in Excel or pandas.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import math3d
from .capture import Capture
from .closure import ClosureInfo, ClosureOptions
from .solve import PoseSet


def _flip_yz() -> np.ndarray:
    return np.diag([1.0, -1.0, -1.0])


def display_poses(cap: Capture, poses: PoseSet) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rotate the raster-frame poses into the video's displayed orientation."""
    hint = cap.orientation_hint
    M = math3d.camera_roll(hint)
    R_disp = np.einsum("nij,jk->nik", poses.R, M)
    intr = math3d.rotate_intrinsics(cap.raster_intrinsics(), hint)
    return R_disp, poses.p.copy(), intr


def _matrix4(R: np.ndarray, t: np.ndarray) -> list[list[float]]:
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = t
    return [[float(v) for v in row] for row in m]


def export_session(
    cap: Capture,
    poses: PoseSet,
    out_dir: Path,
    closure_options: ClosureOptions | None = None,
    closure_info: ClosureInfo | None = None,
    extract_frames: bool = False,
    jpeg_quality: int = 2,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    R_disp, p, intr = display_poses(cap, poses)
    R_gl = R_disp @ _flip_yz()

    # --- transforms.json --------------------------------------------------
    frames = []
    for i in range(len(poses)):
        frames.append(
            {
                "file_path": "frames/%05d.jpg" % (i + 1),
                "transform_matrix": _matrix4(R_gl[i], p[i]),
                "timestamp_s": float(poses.seconds[i]),
            }
        )
    transforms = {
        "camera_model": "OPENCV",
        "fl_x": float(intr["fx"]),
        "fl_y": float(intr["fy"]),
        "cx": float(intr["cx"]),
        "cy": float(intr["cy"]),
        "w": int(intr["width"]),
        "h": int(intr["height"]),
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": frames,
        "trajviewer": {
            "convention": "camera-to-world, OpenGL (x right, y up, z backwards)",
            "world_frame": "Z up, yaw origin arbitrary (no magnetometer evidence)",
            "source": poses.source,
            "orientation_hint_deg": int(cap.orientation_hint),
            "note": "Intrinsics describe the rotated (portrait) frames written by the frame extractor.",
        },
    }
    (out / "transforms.json").write_text(json.dumps(transforms, indent=2), encoding="utf-8")

    # --- poses.csv --------------------------------------------------------
    q_disp = np.stack([math3d.matrix_to_q(R) for R in R_disp])
    lines = [
        "frame,timestamp_s,x_m,y_m,z_m,qw,qx,qy,qz,"
        "r00,r01,r02,r10,r11,r12,r20,r21,r22,speed_m_s"
    ]
    for i in range(len(poses)):
        R = R_disp[i]
        q = q_disp[i]
        lines.append(
            "%d,%.9f,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f"
            % (
                i + 1,
                float(poses.seconds[i]),
                p[i, 0],
                p[i, 1],
                p[i, 2],
                q[0],
                q[1],
                q[2],
                q[3],
                R[0, 0],
                R[0, 1],
                R[0, 2],
                R[1, 0],
                R[1, 1],
                R[1, 2],
                R[2, 0],
                R[2, 1],
                R[2, 2],
                float(poses.speed[i]),
            )
        )
    (out / "poses.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- meta -------------------------------------------------------------
    meta = {
        "tool": "TrajViewer",
        "capture": cap.source.name,
        "device": cap.meta.get("device", {}),
        "frames": len(poses),
        "duration_s": float(poses.seconds[-1] - poses.seconds[0]) if len(poses) else 0.0,
        "pose_source": poses.source,
        "solver_notes": poses.notes,
        "intrinsics_display": intr,
        "intrinsics_raster": cap.raster_intrinsics(),
        "orientation_hint_deg": int(cap.orientation_hint),
        "closure": None
        if closure_info is None or not closure_info.enabled
        else {
            "mode": closure_info.mode,
            "strength": closure_info.strength,
            "translation_error_before_m": closure_info.translation_error_m,
            "rotation_error_before_deg": closure_info.rotation_error_deg,
            "translation_error_after_m": closure_info.translation_error_after_m,
            "rotation_error_after_deg": closure_info.rotation_error_after_deg,
            "max_shift_m": closure_info.max_shift_m,
        },
        "world": {
            "up": "+Z",
            "yaw": "arbitrary at capture start",
            "units": "metres",
            "note": "IMU-only scale/heading: relative, not survey grade.",
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    extracted = 0
    if extract_frames:
        extracted = extract_video_frames(cap, out / "frames", quality=jpeg_quality)

    return {"path": str(out), "frames": len(poses), "extracted": extracted}


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def extract_video_frames(cap: Capture, frames_dir: Path, quality: int = 2) -> int:
    """Decode the mp4 into ``frames/00001.jpg`` with ffmpeg (auto-rotated)."""
    ffmpeg = ffmpeg_path()
    if ffmpeg is None:
        raise RuntimeError("未找到 ffmpeg，无法抽帧。请安装 ffmpeg 并加入 PATH。")
    frames_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = None
    try:
        video = cap.source.video_path() if cap.source.kind == "dir" else None
        if video is None:
            tmp_dir = tempfile.mkdtemp(prefix="trajviewer_")
            video = Path(tmp_dir) / "video.mp4"
            with cap.source.open_binary("video.mp4") as src, open(video, "wb") as dst:
                shutil.copyfileobj(src, dst)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-qscale:v",
            str(quality),
            str(frames_dir / "%05d.jpg"),
        ]
        subprocess.run(cmd, check=True)
        return len(list(frames_dir.glob("*.jpg")))
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def load_export(path: str | Path) -> dict:
    """Read back a transforms.json produced by this tool (used by tests)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
