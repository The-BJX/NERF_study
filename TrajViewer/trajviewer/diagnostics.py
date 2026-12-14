"""Quality checks that answer one question: is this take worth training on?

The panel is deliberately blunt.  A capture for NeRF needs (a) trustworthy
poses, (b) a closed/explicit camera path, (c) enough parallax, and (d) frames
that are sharp.  Each row below maps to one of those.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .capture import Capture, frame_video_pairs
from .closure import ClosureInfo, measure
from .solve import GRAVITY, PoseSet


@dataclass
class Check:
    key: str
    label: str
    value: str
    status: str  # ok | warn | bad | info
    detail: str = ""
    critical: bool = True  # advisory checks do not change the verdict


def _status_of(ok: bool, warn: bool) -> str:
    if ok:
        return "ok"
    return "warn" if warn else "bad"


def run_checks(
    cap: Capture,
    poses: PoseSet,
    closure: ClosureInfo | None = None,
    recorded: dict | None = None,
) -> list[Check]:
    checks: list[Check] = []

    # --- 1. pose stream ---------------------------------------------------
    rec = recorded or (poses.diagnostics.get("recorded", {}) or {})
    lin_p95 = rec.get("lin_accel_p95")
    lin_mean = rec.get("lin_accel_mean")
    if lin_p95 is not None:
        ratio = lin_p95 / GRAVITY
        if ratio > 1.8:
            checks.append(
                Check(
                    "pose_stream",
                    "记录的位姿流",
                    "发散（%.1f g）" % ratio,
                    "bad",
                    "pose.csv 的线性加速度峰值 ≈ %.1f m/s²（≈%.1f g）：重力补偿符号错误，"
                    "记录轨迹已不可用，本工具改用重积分解算。" % (lin_p95, ratio),
                    critical=False,
                )
            )
        elif ratio > 1.2:
            checks.append(
                Check(
                    "pose_stream",
                    "记录的位姿流",
                    "偏大（%.2f g）" % ratio,
                    "warn",
                    "记录的线性加速度偏大（均值 %.1f m/s²），建议检查标定或改用重积分解算。" % (lin_mean or 0.0),
                )
            )
        else:
            checks.append(Check("pose_stream", "记录的位姿流", "正常（%.2f g）" % ratio, "ok", ""))

    # --- 2. IMU sampling --------------------------------------------------
    if cap.gyro and cap.accel:
        gt = cap.gyro["t_ns"]
        at = cap.accel["t_ns"]
        g_hz = (len(gt) - 1) / max((gt[-1] - gt[0]) * 1e-9, 1e-9)
        gaps_g = np.diff(gt) * 1e-6
        gaps_a = np.diff(at) * 1e-6
        worst = max(float(gaps_g.max()) if len(gaps_g) else 0.0, float(gaps_a.max()) if len(gaps_a) else 0.0)
        checks.append(
            Check(
                "imu",
                "IMU 采样",
                "%.0f Hz / 最大间隔 %.0f ms" % (g_hz, worst),
                _status_of(worst < 60.0, worst < 120.0),
                "陀螺 %d 点，加速度计 %d 点" % (len(gt), len(at)),
            )
        )
    else:
        if poses.source == "recorded":
            checks.append(
                Check(
                    "imu",
                    "IMU 采样",
                    "无（仅位姿）",
                    "info",
                    "该采集没有 gyro.csv / accel.csv，按记录的融合位姿显示。",
                )
            )
        else:
            checks.append(Check("imu", "IMU 采样", "缺失", "warn", "没有 gyro.csv / accel.csv，无法重积分。"))

    # --- 3. frame <-> IMU sync -------------------------------------------
    pairs = frame_video_pairs(cap)
    if pairs.get("available"):
        jitter_us = pairs["offset_jitter_ns"] * 1e-3
        spread_us = pairs["offset_spread_ns"] * 1e-3
        checks.append(
            Check(
                "sync",
                "帧 / 视频时间对齐",
                "抖动 %.1f µs" % jitter_us,
                _status_of(jitter_us < 200.0, jitter_us < 1000.0),
                "常量偏移 %.1f s（媒体时钟）；逐帧残差峰峰值 %.1f µs" % (pairs["offset_ns"] * 1e-9, spread_us),
            )
        )
    else:
        checks.append(Check("sync", "帧 / 视频时间对齐", "无法验证", "warn", "缺少 video_frames.csv"))

    # --- 4. frame rate / duration ----------------------------------------
    dt = np.diff(poses.t_ns) * 1e-9
    if len(dt):
        fps = 1.0 / float(np.median(dt))
        worst_ms = float(dt.max() * 1e3)
        checks.append(
            Check(
                "frames",
                "帧率",
                "%.0f fps / %d 帧" % (fps, len(poses)),
                _status_of(worst_ms < 1000.0 / fps * 3.0, worst_ms < 1000.0 / fps * 8.0),
                "时长 %.2f s，最大帧间隔 %.0f ms" % (poses.seconds[-1] if len(poses) else 0.0, worst_ms),
            )
        )

    # --- 5. parallax ------------------------------------------------------
    path = poses.path_length()
    extent = poses.extent()
    checks.append(
        Check(
            "parallax",
            "运动量 / 视差",
            "路径 %.2f m" % path,
            _status_of(path > 0.4, path > 0.15),
            "包围盒对角 %.2f m，最大速度 %.2f m/s" % (extent, float(poses.speed.max()) if len(poses) else 0.0),
        )
    )

    # --- 6. loop closure --------------------------------------------------
    t_err, r_err = measure(poses)
    if closure is not None and closure.enabled:
        after_t, after_r = closure.translation_error_after_m, closure.rotation_error_after_deg
        checks.append(
            Check(
                "loop",
                "首尾重合（已修正）",
                "%.3f m / %.2f°" % (after_t, after_r),
                _status_of(after_t < 0.03 and after_r < 1.0, after_t < 0.1 and after_r < 3.0),
                "修正前 %.3f m / %.2f°；单帧最大修正 %.3f m" % (t_err, r_err, closure.max_shift_m),
            )
        )
    else:
        checks.append(
            Check(
                "loop",
                "首尾重合",
                "%.3f m / %.2f°" % (t_err, r_err),
                _status_of(t_err < 0.05 and r_err < 2.0, t_err < 0.4 and r_err < 8.0),
                "未启用闭环修正；好的手持环拍通常 < 0.3 m / < 10°",
            )
        )
    # The loop check is advisory: an open path still trains, it just cannot be
    # de-drifted with the coincident-endpoints prior.
    checks[-1].critical = False

    # --- 7. exposure ------------------------------------------------------
    if len(cap.frames) and np.any(cap.frames.exposure_ns > 0):
        exp_ms = float(np.median(cap.frames.exposure_ns)) * 1e-6
        vmax = float(poses.speed.max()) if len(poses) else 0.0
        blur_px = vmax * exp_ms * 1e-3 * 1000.0  # px per metre at 1 m depth, roughly
        checks.append(
            Check(
                "exposure",
                "曝光 / 拖影",
                "%.1f ms" % exp_ms,
                _status_of(blur_px < 15.0, blur_px < 40.0),
                "最快速 %.2f m/s 时约 %.0f px/m 模糊（按 1 m 深度估算）" % (vmax, blur_px),
            )
        )

    # --- 8. intrinsics ----------------------------------------------------
    intr = cap.raster_intrinsics()
    plausible = intr["fx"] > 0 and intr["fy"] > 0 and 0 < intr["cx"] < intr["width"] and 0 < intr["cy"] < intr["height"]
    checks.append(
        Check(
            "intrinsics",
            "内参",
            "f=%.0f/%.0f px" % (intr["fx"], intr["fy"]),
            _status_of(plausible, plausible),
            "%dx%d，主点 (%.0f, %.0f)，显示旋转 %d°"
            % (intr["width"], intr["height"], intr["cx"], intr["cy"], cap.orientation_hint),
        )
    )

    # --- 9. roll / horizon ------------------------------------------------
    fwd_z = poses.R[:, 2, 2]
    elevation = np.degrees(np.arcsin(np.clip(fwd_z, -1.0, 1.0)))
    tilt = float(np.median(np.abs(elevation)))
    checks.append(
        Check(
            "horizon",
            "视线倾角",
            "%.0f°" % tilt,
            "info",
            "相机光轴平均偏离水平面 %.0f°（俯角为正）。俯拍太多时 NeRF 的尺度会更好，但纹理更难。" % tilt,
        )
    )
    return checks


def summary(checks: list[Check]) -> dict:
    counts = {"ok": 0, "warn": 0, "bad": 0, "info": 0}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    critical = [c for c in checks if c.critical]
    if any(c.status == "bad" for c in critical):
        verdict, tone = "不可用", "bad"
    elif any(c.status == "warn" for c in critical):
        verdict, tone = "可用，有风险", "warn"
    elif any(c.status == "bad" for c in checks):
        verdict, tone = "可用（记录位姿发散，已重解算）", "warn"
    else:
        verdict, tone = "良好", "ok"
    return {"counts": counts, "verdict": verdict, "tone": tone}
