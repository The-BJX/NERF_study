"""Command line entry point.

    python -m trajviewer                      # open the viewer (file dialog)
    python -m trajviewer capture.zip          # open a capture
    python -m trajviewer capture.zip --check  # print the quality report
    python -m trajviewer capture.zip --export out/ --frames
    python -m trajviewer capture.zip --preview shot.png
    python -m trajviewer --selftest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__
from . import closure as closure_mod
from . import diagnostics as diag_mod
from . import math3d
from .capture import load_capture
from .solve import PoseSet, SolveOptions, solve


def _fix_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def _fmt_pose(poses: PoseSet, i: int) -> str:
    R = poses.R[i]
    yaw = np.degrees(np.arctan2(R[1, 2], R[0, 2]))
    pitch = np.degrees(np.arcsin(np.clip(R[2, 2], -1.0, 1.0)))
    p = poses.p[i]
    return "p=(%7.3f %7.3f %7.3f) yaw=%6.1f° pitch=%5.1f°" % (p[0], p[1], p[2], yaw, pitch)


def cmd_check(path: str, args) -> int:
    cap = load_capture(path)
    poses = solve(cap, SolveOptions(source=args.source))
    ok, reason = closure_mod.plausibility(poses)
    enabled = {"on": True, "off": False, "auto": ok}[args.closure]
    corr_opts = closure_mod.ClosureOptions(enabled=enabled, mode=args.mode, strength=args.strength)
    corrected, info = closure_mod.apply(poses, corr_opts)
    checks = diag_mod.run_checks(cap, poses, info if enabled else None)

    print(f"TrajViewer {__version__}")
    print(f"素材      {cap.source.name}  ({cap.source.kind})")
    print(f"设备      {cap.device_label}  Android {cap.meta.get('device', {}).get('android_release', '?')}")
    print(f"帧        {len(poses)} @ {cap.fps:.1f} fps, {cap.duration_s:.2f} s")
    intr = cap.raster_intrinsics()
    print(f"相机      {intr['width']}x{intr['height']}  f={intr['fx']:.0f}/{intr['fy']:.0f}  hint={cap.orientation_hint}°")
    print(f"解算      {poses.source}")
    for note in poses.notes:
        print(f"  · {note}")
    print(f"轨迹      路径 {poses.path_length():.3f} m, 包围盒 {poses.extent():.3f} m, 最大速度 {poses.speed.max():.2f} m/s")
    print(
        f"首尾      {info.translation_error_m:.3f} m / {info.rotation_error_deg:.1f}°"
        + (f"（修正后 {info.translation_error_after_m:.3f} m / {info.rotation_error_after_deg:.1f}°）" if enabled else "（未修正）")
    )
    print(f"先验      {'成立' if ok else '可疑'} — {reason}")
    print(f"闭环      {'启用' if enabled else '关闭'}（--closure {args.closure}）")
    print()
    print("质量诊断")
    for check in checks:
        mark = {"ok": "✓", "warn": "!", "bad": "✗", "info": "·"}[check.status]
        print(f"  {mark} {check.label:<12} {check.value:<22} {check.detail}")
    summary = diag_mod.summary(checks)
    print()
    print(f"结论      {summary['verdict']}  ({summary['counts']})")
    print()
    print("关键帧")
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        i = int(round(frac * (len(poses) - 1)))
        print(f"  #{i + 1:4d} t={poses.seconds[i]:6.2f}s  {_fmt_pose(poses, i)}")
    return 0 if summary["tone"] != "bad" else 2


def cmd_export(path: str, args) -> int:
    from . import export as export_mod

    cap = load_capture(path)
    poses = solve(cap, SolveOptions(source=args.source))
    enabled = args.closure != "off"
    if args.closure == "auto":
        enabled = closure_mod.plausibility(poses)[0]
    opts = closure_mod.ClosureOptions(enabled=enabled, mode=args.mode, strength=args.strength)
    corrected, info = closure_mod.apply(poses, opts)
    result = export_mod.export_session(
        cap,
        corrected if enabled else poses,
        Path(args.export),
        closure_options=opts,
        closure_info=info,
        extract_frames=args.frames,
    )
    print(f"已导出 {result['frames']} 帧 → {result['path']}")
    if args.frames:
        print(f"已抽帧 {result['extracted']} 张 → {result['path']}/frames")
    print(f"闭环：{'开' if enabled else '关'}  {info.translation_error_m:.3f} m → {info.translation_error_after_m:.3f} m")
    return 0


def cmd_preview(path: str, args) -> int:
    from . import export as export_mod
    from . import render

    cap = load_capture(path)
    poses = solve(cap, SolveOptions(source=args.source))
    enabled = args.closure != "off"
    if args.closure == "auto":
        enabled = closure_mod.plausibility(poses)[0]
    opts = closure_mod.ClosureOptions(enabled=enabled, mode=args.mode, strength=args.strength)
    corrected, info = closure_mod.apply(poses, opts)
    intr_disp = cap.raster_intrinsics()
    size = max(0.02, min(0.8, poses.extent() * 0.07))
    scene = render.build_scene(poses if not enabled else corrected, intr_disp, size)
    raw = render.build_scene(poses, intr_disp, size) if enabled else None

    w, h = (int(v) for v in args.size.lower().split("x"))
    renderer = render.Renderer(w, h)
    view = render.fit_view(scene.p, w / h)
    if args.yaw is not None:
        view.yaw_deg = args.yaw
    if args.pitch is not None:
        view.pitch_deg = args.pitch
    draw = render.DrawOptions(
        show_grid=True,
        show_frustums=True,
        show_raw=enabled,
        show_correction=enabled,
        selected=max(0, len(scene.p) // 2),
    )
    img, _ = renderer.render(view, scene, raw, draw, scale=2.0, closure_active=enabled)
    out = Path(args.preview)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"已渲染 {out}  ({w}x{h})")
    return 0


def cmd_selftest() -> int:
    from . import tests_selfcheck

    return tests_selfcheck.main()


def main(argv: list[str] | None = None) -> int:
    _fix_console()
    parser = argparse.ArgumentParser(prog="trajviewer", description="相机轨迹预览与闭环去误差")
    parser.add_argument("capture", nargs="?", help="采集文件夹或 .zip；留空则打开图形界面并弹出文件选择")
    parser.add_argument("--check", action="store_true", help="打印质量诊断报告")
    parser.add_argument("--export", metavar="DIR", help="导出 transforms.json / poses.csv")
    parser.add_argument("--frames", action="store_true", help="导出时一并抽帧（需要 ffmpeg）")
    parser.add_argument("--preview", metavar="PNG", help="无界面渲染一张预览图")
    parser.add_argument("--size", default="1600x1000", help="预览图尺寸，默认 1600x1000")
    parser.add_argument("--yaw", type=float, default=None)
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument("--closure", choices=["auto", "on", "off"], default="auto", help="首尾重合先验，默认 auto")
    parser.add_argument("--mode", choices=["motion", "smooth", "linear"], default="motion")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--source", choices=["auto", "reintegrate", "recorded"], default="auto")
    parser.add_argument("--selftest", action="store_true", help="运行内置自检")
    parser.add_argument("--version", action="version", version=f"TrajViewer {__version__}")
    args = parser.parse_args(argv)

    if args.selftest:
        return cmd_selftest()
    if args.capture is None and (args.check or args.export or args.preview):
        parser.error("需要指定采集路径")

    if args.check:
        return cmd_check(args.capture, args)
    if args.export:
        return cmd_export(args.capture, args)
    if args.preview:
        return cmd_preview(args.capture, args)

    # GUI
    import tkinter as tk

    from .ui import TrajViewerApp

    root = tk.Tk()
    TrajViewerApp(root, initial=args.capture)
    root.mainloop()
    return 0
