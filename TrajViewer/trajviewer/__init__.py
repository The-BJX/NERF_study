"""TrajViewer - camera-trajectory preview and loop-closure de-drifting.

The package is deliberately light: numpy for the maths and Pillow + Tkinter for
the interactive window, so it runs on a stock Windows Python install.
"""

__version__ = "0.1.0"
__all__ = ["capture", "closure", "diagnostics", "export", "math3d", "solve"]
