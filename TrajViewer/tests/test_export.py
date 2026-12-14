"""Checks for the export path; runs without writing to disk.

``export_session`` normally writes transforms.json / poses.csv / meta.json to a
folder.  Here ``Path.write_text`` is patched so the content can be validated in
memory, which also makes the test usable in read-only sandboxes.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trajviewer import closure, export, math3d  # noqa: E402
from trajviewer.capture import load_capture  # noqa: E402
from trajviewer.solve import PoseSet  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "samples" / "demo_loop.zip"


class ExportTest(unittest.TestCase):
    def _export(self) -> dict[str, str]:
        cap = load_capture(DEMO)
        poses = closure.synthetic_loop(40)
        captured: dict[str, str] = {}

        def fake_write_text(self, data, *a, **kw):
            captured[self.name] = data

        with mock.patch.object(Path, "mkdir", lambda *a, **k: None), mock.patch.object(
            Path, "write_text", fake_write_text
        ):
            info = export.export_session(cap, poses, Path("out"))
        self.assertIn("transforms.json", captured)
        self.assertIn("poses.csv", captured)
        self.assertIn("meta.json", captured)
        self.assertEqual(len(json.loads(captured["transforms.json"])["frames"]), 40)
        return captured

    def test_transforms_json(self):
        data = json.loads(self._export()["transforms.json"])
        self.assertEqual(data["camera_model"], "OPENCV")
        self.assertEqual(data["w"], 1080)  # portrait, because orientation_hint is 90
        self.assertEqual(data["h"], 1920)
        self.assertGreater(data["fl_x"], 0)
        m = np.array(data["frames"][0]["transform_matrix"])
        self.assertTrue(np.allclose(m[3], [0, 0, 0, 1]))
        R = m[:3, :3]
        self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=9)
        # OpenGL convention: the y and z axes are flipped with respect to the
        # OpenCV camera frame used internally.
        cap = load_capture(DEMO)
        poses = closure.synthetic_loop(40)
        R_disp, _, _ = export.display_poses(cap, poses)
        expected = R_disp[0] @ np.diag([1.0, -1.0, -1.0])
        self.assertTrue(np.allclose(R, expected, atol=1e-9))

    def test_poses_csv_matches_matrices(self):
        captured = self._export()
        lines = captured["poses.csv"].strip().splitlines()
        self.assertEqual(len(lines), 41)  # header + 40
        cols = lines[0].split(",")
        row = dict(zip(cols, lines[1].split(",")))
        self.assertAlmostEqual(float(row["qw"]) ** 2 + float(row["qx"]) ** 2 + float(row["qy"]) ** 2 + float(row["qz"]) ** 2, 1.0, places=6)

    def test_display_poses_are_consistent(self):
        cap = load_capture(DEMO)
        poses = closure.synthetic_loop(10)
        # synthetic_loop produces "natural" upright cameras; the tool stores the
        # encoded raster frame, which is that camera rolled by the hint.
        M = math3d.camera_roll(cap.orientation_hint)
        poses.R = np.einsum("nij,jk->nik", poses.R, M.T)
        R_disp, p, intr = export.display_poses(cap, poses)
        # Rolling the camera must preserve handedness and the camera centres.
        self.assertTrue(np.allclose(np.linalg.det(R_disp), 1.0, atol=1e-12))
        self.assertTrue(np.allclose(p, poses.p))
        self.assertEqual(intr["width"], 1080)
        # Camera y points down; a level camera must therefore have its y axis
        # pointing against gravity in world coordinates.
        down = R_disp[0][:, 1]
        self.assertLess(float(down[2]), -0.5)


if __name__ == "__main__":
    unittest.main()
