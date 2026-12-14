"""Tkinter front end for TrajViewer.

Design notes
------------
* One window, dark instrument-panel styling, custom widgets (no ttk chrome) so
  the tool looks the same on every Windows machine.
* The 3D view is a Pillow render uploaded as a single ``PhotoImage``; HUD text is
  drawn as Tk canvas items so Chinese labels stay crisp at any DPI.
* Solving happens on a worker thread; the UI only touches Tk on the main thread.
"""

from __future__ import annotations

import math
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import ImageTk

from . import closure as closure_mod
from . import diagnostics as diag_mod
from . import export as export_mod
from . import render
from .capture import Capture, load_capture
from .solve import PoseSet, SolveOptions, solve


# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
BG = "#0a0d13"
PANEL = "#11151e"
PANEL_2 = "#151a25"
BORDER = "#202736"
TEXT = "#e6edf3"
MUTED = "#8b97ab"
DIM = "#5a6779"
ACCENT = "#4fd6ff"
ACCENT_DIM = "#1d4a5c"
GOOD = "#7ee787"
WARN = "#ffb454"
BAD = "#ff6e69"

UI_FONT = "Microsoft YaHei UI"
MONO_FONT = "Consolas"


def font(size: int, weight: str = "normal") -> tuple:
    return (UI_FONT, size, weight)


def mono(size: int, weight: str = "normal") -> tuple:
    return (MONO_FONT, size, weight)


# --------------------------------------------------------------------------- #
# Small widgets
# --------------------------------------------------------------------------- #
class Button(tk.Label):
    def __init__(self, master, text, command, kind="ghost", **kw):
        self.kind = kind
        palette = {
            "ghost": (PANEL_2, BORDER, TEXT, "#1d2432"),
            "primary": ("#12333d", "#1f5a6b", ACCENT, "#16414d"),
            "danger": ("#33181a", "#5a2a2d", BAD, "#42201f"),
            "flat": (PANEL_2, PANEL_2, MUTED, "#1d2432"),
        }[kind]
        bg, border, fg, hover = palette
        super().__init__(
            master,
            text=text,
            bg=bg,
            fg=fg,
            font=font(9),
            padx=11,
            pady=5,
            bd=0,
            highlightthickness=1,
            highlightbackground=border,
            highlightcolor=border,
            cursor="hand2",
            **kw,
        )
        self._bg = bg
        self._hover = hover
        self._command = command
        self.bind("<Enter>", lambda e: self.configure(bg=self._hover))
        self.bind("<Leave>", lambda e: self.configure(bg=self._bg))
        self.bind("<Button-1>", lambda e: self._command() if self._command else None)

    def set_text(self, text: str) -> None:
        self.configure(text=text)


class Section(tk.Frame):
    """A titled block with a hairline separator above it."""

    def __init__(self, master, title: str, subtitle: str = ""):
        super().__init__(master, bg=PANEL)
        line = tk.Frame(self, bg=BORDER, height=1)
        line.pack(fill="x", pady=(10, 0))
        head = tk.Frame(self, bg=PANEL)
        head.pack(fill="x", pady=(8, 4))
        tk.Label(head, text=title, bg=PANEL, fg=TEXT, font=font(9, "bold"), anchor="w").pack(side="left")
        if subtitle:
            tk.Label(head, text=subtitle, bg=PANEL, fg=DIM, font=font(8), anchor="e").pack(side="right")
        self.body = tk.Frame(self, bg=PANEL)
        self.body.pack(fill="x")


class KVRow(tk.Frame):
    def __init__(self, master, key: str, value: str = "", value_font=None, color=TEXT):
        super().__init__(master, bg=PANEL)
        self.key = tk.Label(self, text=key, bg=PANEL, fg=MUTED, font=font(8), anchor="w")
        self.key.pack(side="left")
        self.value = tk.Label(
            self, text=value, bg=PANEL, fg=color, font=value_font or mono(8), anchor="e"
        )
        self.value.pack(side="right")

    def set(self, value: str, color: str | None = None) -> None:
        self.value.configure(text=value)
        if color:
            self.value.configure(fg=color)


class Toggle(tk.Frame):
    """A small iOS-style switch drawn on a canvas."""

    def __init__(self, master, label: str, value: bool, command=None, hint: str = ""):
        super().__init__(master, bg=PANEL)
        self.value = bool(value)
        self.command = command
        self.canvas = tk.Canvas(self, width=38, height=20, bg=PANEL, highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(side="left")
        self.label = tk.Label(self, text=label, bg=PANEL, fg=TEXT, font=font(9), cursor="hand2", anchor="w")
        self.label.pack(side="left", padx=(8, 0), fill="x", expand=True)
        self.hint = tk.Label(self, text=hint, bg=PANEL, fg=DIM, font=mono(8))
        self.hint.pack(side="right")
        for w in (self.canvas, self.label):
            w.bind("<Button-1>", lambda e: self.toggle())
        self._paint()

    def _paint(self) -> None:
        c = self.canvas
        c.delete("all")
        on = self.value
        track = ACCENT_DIM if on else "#242b39"
        knob = ACCENT if on else "#57637a"
        c.create_oval(1, 2, 17, 18, fill=track, outline=track)
        c.create_oval(21, 2, 37, 18, fill=track, outline=track)
        c.create_rectangle(9, 2, 29, 18, fill=track, outline=track)
        x = 28 if on else 10
        c.create_oval(x - 7, 3, x + 7, 17, fill=knob, outline="")

    def toggle(self) -> None:
        self.value = not self.value
        self._paint()
        if self.command:
            self.command(self.value)

    def set(self, value: bool) -> None:
        if value != self.value:
            self.value = value
            self._paint()


class Segmented(tk.Frame):
    def __init__(self, master, options: list[tuple[str, str]], value: str, command=None):
        super().__init__(master, bg=PANEL_2, highlightthickness=1, highlightbackground=BORDER)
        self.command = command
        self.value = value
        self.buttons: dict[str, tk.Label] = {}
        for key, label in options:
            b = tk.Label(self, text=label, bg=PANEL_2, fg=MUTED, font=font(8), padx=8, pady=4, cursor="hand2")
            b.pack(side="left", fill="x", expand=True)
            b.bind("<Button-1>", lambda e, k=key: self.select(k))
            self.buttons[key] = b
        self._paint()

    def _paint(self) -> None:
        for key, b in self.buttons.items():
            if key == self.value:
                b.configure(bg=ACCENT_DIM, fg=ACCENT)
            else:
                b.configure(bg=PANEL_2, fg=MUTED)

    def select(self, key: str) -> None:
        if key == self.value:
            return
        self.value = key
        self._paint()
        if self.command:
            self.command(key)


class SlimSlider(tk.Canvas):
    """A thin horizontal slider with a numeric readout."""

    def __init__(self, master, value: float, command=None, width=300):
        super().__init__(master, height=26, bg=PANEL, highlightthickness=0, bd=0, width=width)
        self._value = max(0.0, min(1.0, float(value)))
        self.command = command
        self.bind("<Configure>", lambda e: self._paint())
        self.bind("<Button-1>", self._on_click)
        self.bind("<B1-Motion>", self._on_click)
        self.bind("<ButtonRelease-1>", lambda e: self._fire(final=True))

    def set(self, value: float, notify: bool = False) -> None:
        self._value = max(0.0, min(1.0, float(value)))
        self._paint()
        if notify and self.command:
            self.command(self._value)

    @property
    def value(self) -> float:
        return self._value

    def _geom(self):
        w = max(self.winfo_width(), 40)
        return 8, w - 8

    def _paint(self) -> None:
        self.delete("all")
        x0, x1 = self._geom()
        y = 11
        self.create_line(x0, y, x1, y, fill="#252d3d", width=3, capstyle="round")
        x = x0 + (x1 - x0) * self._value
        self.create_line(x0, y, x, y, fill=ACCENT, width=3, capstyle="round")
        self.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#0a0d13", outline=ACCENT, width=2)

    def _on_click(self, event) -> None:
        x0, x1 = self._geom()
        v = (event.x - x0) / max(x1 - x0, 1)
        self._value = max(0.0, min(1.0, v))
        self._paint()
        self._fire(final=False)

    def _fire(self, final: bool) -> None:
        if self.command:
            self.command(self._value)


class Timeline(tk.Canvas):
    def __init__(self, master, command=None):
        super().__init__(master, height=54, bg=BG, highlightthickness=0, bd=0)
        self.command = command
        self.n = 1
        self.index = 0
        self.duration = 1.0
        self._hover_x = None
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Button-1>", self._seek)
        self.bind("<B1-Motion>", self._seek)
        self.bind("<Motion>", self._on_hover)
        self.bind("<Leave>", self._on_leave)

    def configure_range(self, n: int, duration: float) -> None:
        self.n = max(n, 1)
        self.duration = max(duration, 1e-6)
        self.redraw()

    def set_index(self, index: int) -> None:
        if index != self.index:
            self.index = index
            self._paint_knob()

    def _geom(self):
        w = max(self.winfo_width(), 100)
        return 16, w - 16, 20

    def _index_to_x(self, i: int) -> float:
        x0, x1, _ = self._geom()
        return x0 + (x1 - x0) * (i / max(self.n - 1, 1))

    def _x_to_index(self, x: float) -> int:
        x0, x1, _ = self._geom()
        f = (x - x0) / max(x1 - x0, 1)
        return int(round(max(0.0, min(1.0, f)) * (self.n - 1)))

    def redraw(self) -> None:
        self.delete("all")
        x0, x1, y = self._geom()
        w = x1 - x0
        self.create_line(x0, y, x1, y, fill="#252d3d", width=6, capstyle="round")
        # tenth-of-the-take ticks
        for k in range(11):
            x = x0 + w * k / 10
            self.create_line(x, y + 8, x, y + 11, fill="#2c3547", width=1)
        self.create_text(x0, y + 26, text="0.00 s", anchor="w", fill=DIM, font=mono(8))
        self.create_text(x1, y + 26, text="%.2f s" % self.duration, anchor="e", fill=DIM, font=mono(8))
        self.create_line(x0, y, self._index_to_x(self.index), y, fill=ACCENT, width=6, capstyle="round", tags="prog")
        self._paint_knob()
        if self._hover_x is not None:
            self.create_line(self._hover_x, y - 12, self._hover_x, y + 12, fill="#3a4459", width=1, tags="hover")
            frac = (self._hover_x - x0) / max(w, 1)
            t = max(0.0, min(1.0, frac)) * self.duration
            self.create_text(
                self._hover_x, y - 20, text="%.2f s" % t, fill=MUTED, font=mono(8), tags="hover"
            )

    def _paint_knob(self) -> None:
        x0, x1, y = self._geom()
        x = self._index_to_x(self.index)
        self.delete("knob")
        self.delete("prog")
        self.create_line(x0, y, x, y, fill=ACCENT, width=6, capstyle="round", tags="prog")
        self.create_oval(x - 6, y - 6, x + 6, y + 6, fill=BG, outline=ACCENT, width=2, tags="knob")

    def _seek(self, event) -> None:
        i = self._x_to_index(event.x)
        self.set_index(i)
        self._paint_knob()
        if self.command:
            self.command(i)

    def _on_hover(self, event) -> None:
        self._hover_x = event.x
        self.redraw()

    def _on_leave(self, event) -> None:
        self._hover_x = None
        self.redraw()


class Tooltip:
    def __init__(self, widget, text_getter):
        self.widget = widget
        self.text_getter = text_getter
        self.tip = None
        self.after_id = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _schedule(self, event=None):
        self._cancel()
        self.after_id = self.widget.after(420, self._show)

    def _cancel(self):
        if self.after_id:
            self.widget.after_cancel(self.after_id)
            self.after_id = None

    def _show(self):
        text = self.text_getter()
        if not text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        frame = tk.Frame(self.tip, bg="#1c2330", highlightthickness=1, highlightbackground="#2f3a4d")
        frame.pack()
        tk.Label(
            frame, text=text, bg="#1c2330", fg=TEXT, font=font(8), justify="left", wraplength=320, padx=8, pady=6
        ).pack()

    def _hide(self, event=None):
        self._cancel()
        if self.tip:
            self.tip.destroy()
            self.tip = None


# --------------------------------------------------------------------------- #
# Scrollable sidebar
# --------------------------------------------------------------------------- #
class ScrollColumn(tk.Frame):
    def __init__(self, master, width=380):
        super().__init__(master, bg=PANEL, width=width)
        self.bar = tk.Canvas(self, width=8, bg=PANEL, highlightthickness=0, bd=0, cursor="hand2")
        self.bar.pack(side="right", fill="y")
        self.canvas = tk.Canvas(self, bg=PANEL, highlightthickness=0, bd=0, width=width - 8)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=PANEL)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.bar.bind("<Button-1>", self._bar_drag)
        self.bar.bind("<B1-Motion>", self._bar_drag)
        self.bar.bind("<Configure>", lambda e: self._update_bar())
        self._width = width
        self._bar_drag = False
        self.after(120, self._update_bar)

    def _on_inner(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._update_bar()

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self._win, width=event.width)
        self._width = event.width
        self._on_inner()

    def _on_wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")
        self._update_bar()

    def _bar_drag(self, event):
        self._bar_drag = True
        try:
            first, last = self.canvas.yview()
            span = max(last - first, 1e-6)
            frac = max(0.0, min(1.0, event.y / max(self.bar.winfo_height(), 1)))
            self.canvas.yview_moveto(max(0.0, min(1.0 - span, frac - span * 0.5)))
        except tk.TclError:
            pass
        self._update_bar()

    def _update_bar(self) -> None:
        try:
            first, last = self.canvas.yview()
            h = self.bar.winfo_height()
        except tk.TclError:
            return
        self.bar.delete("all")
        if last - first >= 0.999:
            return
        y0 = max(2, first * h)
        y1 = min(h - 2, last * h)
        if y1 - y0 < 18:
            y1 = y0 + 18
        self.bar.create_rectangle(2, y0, 6, y1, fill="#465672", outline="")

    def bind_wheel_recursive(self) -> None:
        def hook(widget):
            widget.bind("<MouseWheel>", self._on_wheel, add="+")
            for child in widget.winfo_children():
                hook(child)

        hook(self.inner)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
@dataclass
class ViewState:
    view: render.View
    scene: render.SceneData | None = None
    scene_corrected: render.SceneData | None = None


class TrajViewerApp:
    def __init__(self, root: tk.Tk, initial: str | None = None):
        self.root = root
        self.root.title("TrajViewer — 相机轨迹预览与闭环去误差")
        self.root.configure(bg=BG)
        self.root.geometry("1500x960")
        self.root.minsize(1240, 820)

        self.capture: Capture | None = None
        self.poses: PoseSet | None = None
        self.poses_corrected: PoseSet | None = None
        self.closure_info: closure_mod.ClosureInfo | None = None
        self.checks: list[diag_mod.Check] = []
        self.checks_before: list[diag_mod.Check] = []
        self.scene: render.SceneData | None = None
        self.scene_corr: render.SceneData | None = None
        self.renderer: render.Renderer | None = None
        self.view = render.View()
        self.photo = None
        self.screen_pts: np.ndarray | None = None
        self.index = 0
        self.hover = -1
        self.playing = False
        self._play_after = None
        self._render_after = None
        self._idle_after = None
        self._drag = None
        self._drag_moved = 0.0
        self._jobs: queue.Queue = queue.Queue()
        self._busy = False
        self._progress = 0.0
        self._quality = 2.0
        self._show_frustums = True
        self._show_grid = True
        self._show_ground = True
        self._show_raw = True
        self._show_corr = True
        self._solve_source = "auto"
        self._closure_enabled = False
        self._closure_mode = "motion"
        self._closure_strength = 1.0
        self._closure_auto = True

        self._build_ui()
        self.root.after(60, self._poll_jobs)
        self.root.bind("<space>", lambda e: self.toggle_play())
        self.root.bind("<Left>", lambda e: self.step(-1))
        self.root.bind("<Right>", lambda e: self.step(1))
        self.root.bind("<Home>", lambda e: self.seek(0))
        self.root.bind("<End>", lambda e: self.seek(self._frame_count() - 1))
        self.root.bind("f", lambda e: self.fit())
        self.root.bind("g", lambda e: self.toggle_grid())
        self.root.bind("r", lambda e: self.toggle_raw())
        self.root.set_iconname if hasattr(self.root, "set_iconname") else None

        if initial:
            self.root.after(120, lambda: self.load(initial))

    # -- layout ----------------------------------------------------------
    def _build_ui(self) -> None:
        self.topbar = tk.Frame(self.root, bg=BG, height=60)
        self.topbar.pack(fill="x", side="top")
        self.topbar.pack_propagate(False)
        self._build_topbar()

        self.bottom = tk.Frame(self.root, bg=BG, height=104)
        self.bottom.pack(fill="x", side="bottom")
        self.bottom.pack_propagate(False)
        self._build_bottom()

        self.main = tk.Frame(self.root, bg=BG)
        self.main.pack(fill="both", expand=True)

        self.viewport = tk.Frame(self.main, bg=BG)
        self.viewport.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(self.viewport, bg=BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._on_press)
        self.canvas.bind("<B3-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_release)
        self.canvas.bind("<ButtonPress-2>", self._on_press)
        self.canvas.bind("<B2-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit())

        self.sidebar = ScrollColumn(self.main, width=386)
        self.sidebar.pack(side="right", fill="y")
        self.sidebar.pack_propagate(False)

        body = self._sidebar_body(self.sidebar.inner)
        self.sidebar.bind_wheel_recursive()

        # HUD text lives on the canvas, above the rendered image.
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.hud_sub = self.canvas.create_text(20, 18, anchor="nw", fill=MUTED, font=font(9), text="等待数据")
        self.hud_right = self.canvas.create_text(0, 18, anchor="ne", fill=DIM, font=font(8), text="")
        self.hud_hint = self.canvas.create_text(
            0, 0, anchor="se", fill=DIM, font=font(8), text="拖拽旋转 · 右键平移 · 滚轮缩放 · F 复位"
        )
        self.hud_toast = self.canvas.create_text(0, 0, anchor="sw", fill=ACCENT, font=font(9), text="")
        self.hud_progress = self.canvas.create_text(0, 0, anchor="center", fill=ACCENT, font=mono(11), text="")
        self.hud_empty = self.canvas.create_text(
            0,
            0,
            anchor="center",
            justify="center",
            fill=DIM,
            font=font(11),
            text="打开一个采集文件夹或 ZIP\n\n也可先试试 samples/demo_loop.zip\n（合成闭环示例，不需要手机数据）",
        )

    def _build_topbar(self) -> None:
        left = tk.Frame(self.topbar, bg=BG)
        left.pack(side="left", padx=(20, 0), pady=11)
        tk.Label(left, text="TRAJ", bg=BG, fg=TEXT, font=mono(13, "bold")).pack(side="left")
        tk.Label(left, text="VIEWER", bg=BG, fg=ACCENT, font=mono(13, "bold")).pack(side="left")
        tk.Label(left, text="位姿解算 · 轨迹预览 · 闭环去误差", bg=BG, fg=DIM, font=font(8)).pack(
            side="left", padx=(12, 0)
        )
        right = tk.Frame(self.topbar, bg=BG)
        right.pack(side="right", padx=(0, 18), pady=11)
        self.btn_open_dir = Button(right, "打开文件夹", self.choose_folder)
        self.btn_open_dir.pack(side="left", padx=4)
        self.btn_open_zip = Button(right, "打开 ZIP", self.choose_zip, kind="primary")
        self.btn_open_zip.pack(side="left", padx=4)
        self.btn_export = Button(right, "导出位姿", self.export_dialog)
        self.btn_export.pack(side="left", padx=(10, 0))

    def _build_bottom(self) -> None:
        wrap = tk.Frame(self.bottom, bg=BG)
        wrap.pack(fill="both", expand=True, padx=18, pady=(4, 8))

        row = tk.Frame(wrap, bg=BG)
        row.pack(fill="x")
        self.btn_play = Button(row, "▶  播放", self.toggle_play, kind="flat")
        self.btn_play.pack(side="left", padx=(0, 6))
        Button(row, "◀", lambda: self.step(-1), kind="flat").pack(side="left")
        Button(row, "▶", lambda: self.step(1), kind="flat").pack(side="left")
        self.lbl_frame = tk.Label(row, text="—", bg=BG, fg=TEXT, font=mono(10, "bold"))
        self.lbl_frame.pack(side="left", padx=(16, 10))
        self.lbl_time = tk.Label(row, text="", bg=BG, fg=MUTED, font=mono(9))
        self.lbl_time.pack(side="left")
        self.lbl_speed = tk.Label(row, text="", bg=BG, fg=MUTED, font=mono(9))
        self.lbl_speed.pack(side="left", padx=(18, 0))
        self.lbl_pose = tk.Label(row, text="", bg=BG, fg=DIM, font=mono(9), anchor="e")
        self.lbl_pose.pack(side="right")

        self.timeline = Timeline(wrap, command=self.seek)
        self.timeline.pack(fill="x", pady=(2, 0))

    # -- sidebar ---------------------------------------------------------
    def _sidebar_body(self, master) -> tk.Frame:
        pad = tk.Frame(master, bg=PANEL)
        pad.pack(fill="both", expand=True, padx=18, pady=(0, 18))

        # --- data -------------------------------------------------------
        self.sec_data = Section(pad, "数据")
        self.sec_data.pack(fill="x")
        self.kv_file = KVRow(self.sec_data.body, "文件", "—")
        self.kv_device = KVRow(self.sec_data.body, "设备", "—")
        self.kv_size = KVRow(self.sec_data.body, "时长 / 帧", "—")
        self.kv_imu = KVRow(self.sec_data.body, "IMU", "—")
        for row in (self.kv_file, self.kv_device, self.kv_size, self.kv_imu):
            row.pack(fill="x", pady=1)

        # --- solve ------------------------------------------------------
        self.sec_solve = Section(pad, "位姿解算", "solve")
        self.sec_solve.pack(fill="x")
        self.seg_source = Segmented(
            self.sec_solve.body,
            [("auto", "自动"), ("reintegrate", "重积分"), ("recorded", "记录值")],
            "auto",
            command=self.set_source,
        )
        self.seg_source.pack(fill="x", pady=(2, 6))
        self.lbl_solve_note = tk.Label(
            self.sec_solve.body,
            text="等待数据",
            bg=PANEL,
            fg=MUTED,
            font=font(8),
            anchor="w",
            justify="left",
            wraplength=330,
        )
        self.lbl_solve_note.pack(fill="x")

        # --- closure ----------------------------------------------------
        self.sec_closure = Section(pad, "闭环去误差", "loop closure")
        self.sec_closure.pack(fill="x")
        self.tg_closure = Toggle(self.sec_closure.body, "首尾帧位姿重合先验", False, command=self.set_closure_enabled)
        self.tg_closure.pack(fill="x", pady=(0, 6))
        self.seg_weight = Segmented(
            self.sec_closure.body,
            [("motion", "按运动量"), ("smooth", "平滑"), ("linear", "线性")],
            "motion",
            command=self.set_closure_mode,
        )
        self.seg_weight.pack(fill="x")
        srow = tk.Frame(self.sec_closure.body, bg=PANEL)
        srow.pack(fill="x", pady=(6, 0))
        tk.Label(srow, text="强度", bg=PANEL, fg=MUTED, font=font(8)).pack(side="left")
        self.lbl_strength = tk.Label(srow, text="100%", bg=PANEL, fg=TEXT, font=mono(8))
        self.lbl_strength.pack(side="right")
        self.sld_strength = SlimSlider(self.sec_closure.body, 1.0, command=self.set_strength)
        self.sld_strength.pack(fill="x")
        self.kv_loop = KVRow(self.sec_closure.body, "首尾误差", "—")
        self.kv_loop_after = KVRow(self.sec_closure.body, "修正后", "—")
        self.kv_loop_max = KVRow(self.sec_closure.body, "最大单帧修正", "—")
        for row in (self.kv_loop, self.kv_loop_after, self.kv_loop_max):
            row.pack(fill="x", pady=1)
        self.lbl_loop_warn = tk.Label(
            self.sec_closure.body,
            text="",
            bg=PANEL,
            fg=WARN,
            font=font(8),
            anchor="w",
            justify="left",
            wraplength=330,
        )
        self.lbl_loop_warn.pack(fill="x", pady=(4, 0))

        # --- diagnostics ------------------------------------------------
        self.sec_diag = Section(pad, "质量诊断", "quality")
        self.sec_diag.pack(fill="x")
        self.lbl_verdict = tk.Label(
            self.sec_diag.body, text="—", bg=PANEL, fg=MUTED, font=font(9, "bold"), anchor="w"
        )
        self.lbl_verdict.pack(fill="x", pady=(0, 4))
        self.diag_rows: list[tk.Frame] = []

        # --- display ----------------------------------------------------
        self.sec_view = Section(pad, "显示", "view")
        self.sec_view.pack(fill="x")
        grid = tk.Frame(self.sec_view.body, bg=PANEL)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        self.tg_frustums = Toggle(grid, "相机视锥", True, command=lambda v: self.set_flag("frustums", v))
        self.tg_grid = Toggle(grid, "地面网格", True, command=lambda v: self.set_flag("grid", v))
        self.tg_raw = Toggle(grid, "原始轨迹", True, command=lambda v: self.set_flag("raw", v))
        self.tg_corr = Toggle(grid, "修正向量", True, command=lambda v: self.set_flag("corr", v))
        for k, w in enumerate((self.tg_frustums, self.tg_grid, self.tg_raw, self.tg_corr)):
            w.grid(row=k // 2, column=k % 2, sticky="ew", pady=1)

        # --- export -----------------------------------------------------
        self.sec_export = Section(pad, "导出", "export")
        self.sec_export.pack(fill="x")
        erow = tk.Frame(self.sec_export.body, bg=PANEL)
        erow.pack(fill="x", pady=(2, 0))
        self.btn_export2 = Button(erow, "导出 transforms.json", self.export_dialog, kind="primary")
        self.btn_export2.pack(side="left")
        self.btn_export_frames = Button(erow, "并抽帧", self.export_frames_dialog)
        self.btn_export_frames.pack(side="left", padx=6)
        Tooltip(
            self.btn_export2,
            lambda: "每帧位姿 + 内参，OpenGL 相机约定；已按视频显示方向旋转内参。\n可直接被 nerfstudio / instant-ngp 读取。",
        )
        return pad

    # -- job plumbing ----------------------------------------------------
    def _poll_jobs(self) -> None:
        try:
            while True:
                fn, args = self._jobs.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        if self._busy:
            self.canvas.itemconfigure(self.hud_progress, text="解算中 %d%%" % int(self._progress * 100))
            self.canvas.coords(self.hud_progress, self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2)
        else:
            self.canvas.itemconfigure(self.hud_progress, text="")
        try:
            self.root.after(80, self._poll_jobs)
        except tk.TclError:
            pass

    def _post(self, fn, *args) -> None:
        self._jobs.put((fn, args))

    # -- loading ---------------------------------------------------------
    def choose_folder(self) -> None:
        path = filedialog.askdirectory(title="选择 PoseCamera 采集文件夹")
        if path:
            self.load(path)

    def choose_zip(self) -> None:
        path = filedialog.askopenfilename(title="选择采集 ZIP", filetypes=[("Capture ZIP", "*.zip"), ("All", "*.*")])
        if path:
            self.load(path)

    def load(self, path: str) -> None:
        if self._busy:
            return
        self._busy = True
        self._progress = 0.0

        def work():
            cap = load_capture(path)
            self._post(self._on_capture, cap)

        threading.Thread(target=work, daemon=True).start()

    def _on_capture(self, cap: Capture) -> None:
        self.capture = cap
        self._update_capture_panel()
        self._solve_async()

    def _solve_async(self) -> None:
        cap = self.capture
        opts = SolveOptions(source=self._solve_source)

        def work():
            try:
                poses = solve(cap, opts, progress=self._on_progress)
                self._post(self._on_solved, poses)
            except Exception as exc:  # noqa: BLE001
                self._post(self._on_error, str(exc))

        self._busy = True
        self._progress = 0.0
        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, value: float) -> None:
        self._progress = float(value)

    def _on_error(self, message: str) -> None:
        self._busy = False
        messagebox.showerror("TrajViewer", message)
        self.canvas.itemconfigure(self.hud_progress, text="")

    def _on_solved(self, poses: PoseSet) -> None:
        self._busy = False
        self.poses = poses
        self.canvas.itemconfigure(self.hud_empty, state="hidden")
        self.index = min(self.index, len(poses) - 1) if len(poses) else 0
        self.hover = -1

        # Auto-enable closure only when the prior looks believable.
        ok, reason = closure_mod.plausibility(poses)
        self._closure_enabled = ok
        self.tg_closure.set(ok)
        self.lbl_loop_warn.configure(text="" if ok else reason, fg=WARN if not ok else DIM)
        self.lbl_solve_note.configure(text="\n".join(poses.notes) if poses.notes else "已解算")
        self._rebuild_scenes()
        self.fit()
        self._refresh_diagnostics()
        self._refresh_closure_panel()
        self.timeline.configure_range(len(poses), float(poses.seconds[-1]) if len(poses) else 0.0)
        self.timeline.set_index(self.index)
        self._update_hud()
        self._schedule_render(high=True)
        self.set_status("已载入 %d 帧，%s" % (len(poses), "闭环先验成立" if ok else "首尾误差偏大，闭环默认关闭"))

    def _update_capture_panel(self) -> None:
        cap = self.capture
        if cap is None:
            return
        self.kv_file.set(cap.source.name)
        self.kv_device.set(cap.device_label)
        self.kv_size.set("%.2f s / %d 帧" % (cap.duration_s, len(cap.frames)))
        imu = cap.meta.get("capture", {}).get("imu", {}) or {}
        hz = float(imu.get("gyro_hz", 0) or 0)
        samples = int(imu.get("gyro_samples", 0) or 0)
        if hz > 0:
            self.kv_imu.set("%.0f Hz · %d 点" % (hz, samples))
        elif cap.gyro and len(cap.gyro["t_ns"]) > 1:
            t = cap.gyro["t_ns"]
            self.kv_imu.set("%.0f Hz · %d 点" % ((len(t) - 1) / max((t[-1] - t[0]) * 1e-9, 1e-9), len(t)))
        else:
            self.kv_imu.set("—")

    # -- scenes ----------------------------------------------------------
    def _frustum_size(self, poses: PoseSet) -> float:
        return max(0.015, min(0.5, poses.extent() * 0.045))

    def _rebuild_scenes(self) -> None:
        cap = self.capture
        poses = self.poses
        if cap is None or poses is None:
            return
        # poses.R is expressed in the encoded (raster) camera frame, so the
        # frustums use the raster intrinsics; the display rotation is only
        # applied when exporting frames.
        intr = cap.raster_intrinsics()
        size = self._frustum_size(poses)
        self.scene = render.build_scene(poses, intr, size, frustum_budget=170)
        self._apply_closure(build_only=True)

    def _apply_closure(self, build_only: bool = False) -> None:
        poses = self.poses
        if poses is None:
            return
        opts = closure_mod.ClosureOptions(
            enabled=self._closure_enabled,
            mode=self._closure_mode,
            strength=self._closure_strength,
        )
        corrected, info = closure_mod.apply(poses, opts)
        self.poses_corrected = corrected
        self.closure_info = info
        cap = self.capture
        if cap is not None:
            intr = cap.raster_intrinsics()
            size = self._frustum_size(poses)
            self.scene_corr = render.build_scene(corrected, intr, size, frustum_budget=170)
        if not build_only:
            self._refresh_closure_panel()
            self._refresh_diagnostics()

    # -- viewport --------------------------------------------------------
    def _on_canvas_resize(self, event) -> None:
        w, h = max(event.width, 2), max(event.height, 2)
        if self.renderer is None:
            self.renderer = render.Renderer(w, h)
        else:
            self.renderer.resize(w, h)
        self._place_hud()
        self._schedule_render(high=True)

    def _place_hud(self) -> None:
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        self.canvas.coords(self.hud_right, w - 20, 18)
        self.canvas.coords(self.hud_hint, w - 20, h - 16)
        self.canvas.coords(self.hud_toast, 20, h - 16)
        self.canvas.coords(self.hud_progress, w / 2, h / 2)
        self.canvas.coords(self.hud_empty, w / 2, h / 2)

    def fit(self) -> None:
        if self.poses is None:
            return
        aspect = max(self.canvas.winfo_width(), 10) / max(self.canvas.winfo_height(), 10)
        self.view = render.fit_view(self.poses_corrected.p if self._closure_enabled else self.poses.p, aspect)
        self._schedule_render(high=True)

    def _frame_count(self) -> int:
        return len(self.poses) if self.poses is not None else 0

    def seek(self, index: int) -> None:
        n = self._frame_count()
        if n == 0:
            return
        self.index = max(0, min(n - 1, int(index)))
        self.timeline.set_index(self.index)
        self._update_hud()
        self._schedule_render(high=False)

    def step(self, delta: int) -> None:
        self.pause()
        self.seek(self.index + delta)

    def toggle_play(self) -> None:
        if self._frame_count() == 0:
            return
        self.playing = not self.playing
        self.btn_play.set_text("❚❚  暂停" if self.playing else "▶  播放")
        if self.playing:
            self._tick()

    def pause(self) -> None:
        self.playing = False
        self.btn_play.set_text("▶  播放")
        if self._play_after:
            self.root.after_cancel(self._play_after)
            self._play_after = None

    def _tick(self) -> None:
        if not self.playing or self.poses is None:
            return
        fps = self.capture.fps if self.capture else 30.0
        step = max(1, int(round(fps / 30.0)))
        if self.index + step >= len(self.poses) - 1:
            self.seek(len(self.poses) - 1)
            self.pause()
            return
        self.seek(self.index + step)
        self._play_after = self.root.after(max(8, int(1000 / 30)), self._tick)

    def _update_hud(self) -> None:
        poses = self.poses
        if poses is None:
            return
        i = self.index
        self.lbl_frame.configure(text="FRAME %04d / %04d" % (i + 1, len(poses)))
        self.lbl_time.configure(text="t = %.2f s" % poses.seconds[i])
        self.lbl_speed.configure(text="v = %.2f m/s" % poses.speed[i])
        p = poses.p[i]
        self.lbl_pose.configure(text="p = (%.2f, %.2f, %.2f) m" % (p[0], p[1], p[2]))
        state = "闭环 ON" if self._closure_enabled else "闭环 OFF"
        lvl = "warning" if self.checks and any(c.status == "bad" for c in self.checks) else "ok"
        self.canvas.itemconfigure(
            self.hud_sub,
            text="%s   %s" % (self.capture.source.name if self.capture else "", state),
        )
        self.canvas.itemconfigure(self.hud_right, text=self._hud_right_text())

    def _hud_right_text(self) -> str:
        if self.capture is None:
            return ""
        return "%s · %.0f fps · %d px" % (
            self.capture.device_label,
            self.capture.fps,
            self.capture.raster_intrinsics()["width"],
        )

    def set_status(self, text: str, tone: str = "info") -> None:
        color = {"info": ACCENT, "warn": WARN, "bad": BAD, "ok": GOOD}.get(tone, ACCENT)
        self.canvas.itemconfigure(self.hud_toast, text=text, fill=color)
        self.canvas.coords(self.hud_toast, 20, self.canvas.winfo_height() - 16)
        if getattr(self, "_status_after", None):
            self.root.after_cancel(self._status_after)
        self._status_after = self.root.after(6000, lambda: self.canvas.itemconfigure(self.hud_toast, text=""))

    # -- interaction -----------------------------------------------------
    def _on_press(self, event) -> None:
        self._drag = (event.x, event.y, event.num)
        self._drag_moved = 0.0

    def _on_drag(self, event) -> None:
        if self._drag is None:
            return
        x0, y0, button = self._drag
        dx, dy = event.x - x0, event.y - y0
        self._drag = (event.x, event.y, button)
        self._drag_moved += abs(dx) + abs(dy)
        if button == 1:
            self.view.orbit(dx, dy)
        else:
            self.view.pan(dx, dy, max(self.canvas.winfo_height(), 1))
        self._schedule_render(high=False)

    def _on_release(self, event) -> None:
        if self._drag is None:
            return
        button = self._drag[2]
        moved = self._drag_moved
        self._drag = None
        if button == 1 and moved < 4:
            idx = self._pick(event.x, event.y)
            if idx >= 0:
                self.seek(idx)
        if moved >= 4:
            self._schedule_render(high=True)

    def _on_wheel(self, event) -> None:
        self.view.zoom(0.9 if event.delta > 0 else 1.1)
        self._schedule_render(high=True)

    def _on_motion(self, event) -> None:
        idx = self._pick(event.x, event.y)
        if idx != self.hover:
            self.hover = idx
            if idx >= 0:
                self.canvas.itemconfigure(self.hud_hint, text="第 %d 帧 · t=%.2f s" % (idx + 1, self.poses.seconds[idx]))
            else:
                self.canvas.itemconfigure(self.hud_hint, text="拖拽旋转 · 右键平移 · 滚轮缩放 · F 复位")
            self._schedule_render(high=False)

    def _pick(self, x: float, y: float) -> int:
        if self.screen_pts is None or len(self.screen_pts) == 0:
            return -1
        d = np.linalg.norm(self.screen_pts - np.array([x, y]), axis=1)
        i = int(np.argmin(d))
        return i if d[i] <= 16.0 else -1

    # -- rendering -------------------------------------------------------
    def _schedule_render(self, high: bool = False) -> None:
        if self._render_after:
            self.root.after_cancel(self._render_after)
        self._render_after = self.root.after(1 if not high else 12, lambda: self._render(high))

    def _render(self, high: bool) -> None:
        self._render_after = None
        if self.poses is None or self.renderer is None:
            return
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 40 or h < 40:
            return
        if self.renderer.width != w or self.renderer.height != h:
            self.renderer.resize(w, h)
        scene = self.scene_corr if self._closure_enabled else self.scene
        raw = self.scene if self._closure_enabled else None
        if scene is None:
            return
        opts = render.DrawOptions(
            show_grid=self._show_grid,
            show_frustums=self._show_frustums,
            show_raw=self._show_raw and self._closure_enabled,
            show_correction=self._show_corr and self._closure_enabled,
            show_ground_trace=self._show_ground,
            selected=self.index,
            hover=self.hover,
        )
        img, screen = self.renderer.render(
            self.view, scene, raw, opts, scale=2.0 if high else 1.2, closure_active=self._closure_enabled
        )
        self.screen_pts = screen
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.itemconfigure(self.img_item, image=self.photo)
        if high:
            self._quality = 2.0

    # -- controls --------------------------------------------------------
    def set_source(self, key: str) -> None:
        self._solve_source = key
        if self.capture is not None:
            self._solve_async()

    def set_closure_enabled(self, value: bool) -> None:
        self._closure_enabled = bool(value)
        self._apply_closure()
        self._update_hud()
        self._schedule_render(high=True)

    def set_closure_mode(self, key: str) -> None:
        self._closure_mode = key
        self._apply_closure()
        self._schedule_render(high=True)

    def set_strength(self, value: float) -> None:
        self._closure_strength = float(value)
        self.lbl_strength.configure(text="%d%%" % int(round(value * 100)))
        self._apply_closure()
        self._schedule_render(high=False)

    def set_flag(self, name: str, value: bool) -> None:
        if name == "frustums":
            self._show_frustums = value
        elif name == "grid":
            self._show_grid = value
        elif name == "raw":
            self._show_raw = value
        elif name == "corr":
            self._show_corr = value
        self._schedule_render(high=True)

    def toggle_grid(self) -> None:
        self._show_grid = not self._show_grid
        self.tg_grid.set(self._show_grid)
        self._schedule_render(high=True)

    def toggle_raw(self) -> None:
        self._show_raw = not self._show_raw
        self.tg_raw.set(self._show_raw)
        self._schedule_render(high=True)

    # -- panels ----------------------------------------------------------
    def _refresh_closure_panel(self) -> None:
        info = self.closure_info
        if info is None:
            return
        self.kv_loop.set("%.3f m / %.1f°" % (info.translation_error_m, info.rotation_error_deg))
        after = "%.3f m / %.1f°" % (info.translation_error_after_m, info.rotation_error_after_deg)
        self.kv_loop_after.set(after, GOOD if self._closure_enabled else MUTED)
        self.kv_loop_max.set("%.3f m / %.1f°" % (info.max_shift_m, info.max_rotation_shift_deg))
        if not self._closure_enabled:
            self.kv_loop_after.set("未启用", MUTED)

    def _refresh_diagnostics(self) -> None:
        for row in self.diag_rows:
            row.destroy()
        self.diag_rows = []
        if self.capture is None or self.poses is None:
            return
        self.checks_before = diag_mod.run_checks(self.capture, self.poses, None)
        self.checks = diag_mod.run_checks(
            self.capture,
            self.poses,
            self.closure_info if self._closure_enabled else None,
        )
        for check in self.checks:
            row = tk.Frame(self.sec_diag.body, bg=PANEL)
            row.pack(fill="x", pady=1)
            color = {"ok": GOOD, "warn": WARN, "bad": BAD, "info": MUTED}[check.status]
            dot = tk.Canvas(row, width=10, height=10, bg=PANEL, highlightthickness=0, bd=0)
            dot.pack(side="left")
            dot.create_oval(2, 2, 8, 8, fill=color, outline="")
            tk.Label(row, text=check.label, bg=PANEL, fg=TEXT, font=font(8), anchor="w").pack(side="left", padx=(4, 0))
            tk.Label(row, text=check.value, bg=PANEL, fg=color, font=mono(8), anchor="e").pack(side="right")
            if check.detail:
                Tooltip(row, lambda c=check: c.detail)
            self.diag_rows.append(row)

        summary = diag_mod.summary(self.checks)
        tone = {"ok": GOOD, "warn": WARN, "bad": BAD}[summary["tone"]]
        counts = summary["counts"]
        self.lbl_verdict.configure(
            text="%s   （%d 通过 / %d 注意 / %d 严重）" % (summary["verdict"], counts["ok"], counts["warn"], counts["bad"]),
            fg=tone,
        )
        self.canvas.itemconfigure(self.hud_right, text=self._hud_right_text())

    # -- export ----------------------------------------------------------
    def export_dialog(self) -> None:
        if self.capture is None or self.poses is None:
            return
        folder = filedialog.askdirectory(title="选择导出目录")
        if not folder:
            return
        self._export(folder, extract_frames=False)

    def export_frames_dialog(self) -> None:
        if self.capture is None or self.poses is None:
            return
        folder = filedialog.askdirectory(title="选择导出目录（将写入 frames/）")
        if not folder:
            return
        self._export(folder, extract_frames=True)

    def _export(self, folder: str, extract_frames: bool) -> None:
        poses = self.poses_corrected if self._closure_enabled else self.poses
        cap = self.capture
        opts = closure_mod.ClosureOptions(
            enabled=self._closure_enabled, mode=self._closure_mode, strength=self._closure_strength
        )
        self.set_status("正在导出…")
        self._busy = True

        def work():
            try:
                result = export_mod.export_session(
                    cap,
                    poses,
                    Path(folder),
                    closure_options=opts,
                    closure_info=self.closure_info,
                    extract_frames=extract_frames,
                )
                self._post(self._on_exported, result)
            except Exception as exc:  # noqa: BLE001
                self._post(self._on_error, "导出失败：%s" % exc)

        threading.Thread(target=work, daemon=True).start()

    def _on_exported(self, result: dict) -> None:
        self._busy = False
        self.set_status("已导出 %d 帧 → %s" % (result["frames"], result["path"]), "ok")
