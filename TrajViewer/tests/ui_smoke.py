"""Drive the Tk UI through its interactions without a human.

Run directly (``python tests/ui_smoke.py``) on a machine with a desktop; it opens
the demo capture, exercises every control, and fails on any Tk callback error.
"""

from __future__ import annotations

import sys
import traceback
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trajviewer.ui import TrajViewerApp  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "samples" / "demo_loop.zip"
FAILURES: list[str] = []


def report_exception(exc, val, tb):
    FAILURES.append("".join(traceback.format_exception(exc, val, tb)))


def main() -> int:
    root = tk.Tk()
    root.report_callback_exception = report_exception
    app = TrajViewerApp(root, initial=str(DEMO))

    steps = [
        (2500, lambda: app.seek(150)),
        (300, lambda: app.set_closure_enabled(True)),
        (300, lambda: app.set_closure_mode("smooth")),
        (300, lambda: app.set_closure_mode("linear")),
        (300, lambda: app.set_strength(0.5)),
        (300, lambda: app.set_strength(1.0)),
        (300, lambda: app.set_flag("frustums", False)),
        (300, lambda: app.set_flag("frustums", True)),
        (300, lambda: app.toggle_grid()),
        (300, lambda: app.toggle_grid()),
        (300, lambda: app.toggle_play()),
        (1200, lambda: app.pause()),
        (300, lambda: app.step(10)),
        (300, lambda: app.step(-10)),
        (300, lambda: app.set_source("recorded")),
        (2000, lambda: app.set_source("auto")),
        (1500, lambda: app.fit()),
        (300, lambda: app.set_closure_enabled(False)),
        (300, lambda: app.set_closure_enabled(True)),
        (500, lambda: app.seek(len(app.poses) - 1) if app.poses else None),
        (500, lambda: finish(root, app)),
    ]

    def run(i: int = 0):
        if i >= len(steps):
            return
        delay, fn = steps[i]
        root.after(delay, lambda: (fn(), run(i + 1)))

    run()
    root.mainloop()
    if FAILURES:
        print("UI FAILURES:")
        for f in FAILURES:
            print(f)
        return 1
    print("UI smoke test passed")
    return 0


def finish(root: tk.Tk, app: TrajViewerApp) -> None:
    print("frames:", len(app.poses) if app.poses else 0)
    print("checks:", len(app.checks), "closure:", app._closure_enabled)
    print("scene points:", 0 if app.scene is None else len(app.scene.p))
    root.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
