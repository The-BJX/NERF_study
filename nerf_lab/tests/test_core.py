"""Unit tests that do not need a GPU or a trained model.

    python -m tests.test_core        (or: python -m pytest tests -q)
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from common.data import load_scene, pixel_rays, project
from common.torch_utils import rays_for_frame
from gaussian_splatting.rasterizer import (project_gaussians, rasterize,
                                           rasterize_reference)


class TestCameraConventions(unittest.TestCase):
    def test_ray_matches_projection(self):
        """The ray through a pixel must pass through any 3D point seen there."""
        c2w = torch.tensor([
            [-0.0, 0.0, 1.0, 3.0],
            [0.0, 1.0, 0.0, 0.5],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        K = torch.tensor([[600.0, 0, 320.0], [0, 580.0, 240.0], [0, 0, 1]])
        H, W = 480, 640
        o, d = rays_for_frame(c2w, K, H, W)

        # a point 4 units in front of the camera, off-centre
        p_cam = torch.tensor([0.3, -0.2, 4.0])
        p_world = c2w[:3, :3] @ p_cam + c2w[:3, 3]
        u = float(K[0, 0] * 0.3 / 4.0 + K[0, 2])
        v = float(K[1, 1] * -0.2 / 4.0 + K[1, 2])
        iu, iv = int(u), int(v)

        ray_o = o[iv, iu]
        ray_d = d[iv, iu]
        # distance from the point to the ray: bounded by one pixel footprint
        t = torch.dot(p_world - ray_o, ray_d)
        closest = ray_o + t * ray_d
        self.assertLess(float((p_world - closest).norm()), 4.0 / 580.0)
        self.assertGreater(float(t), 0.0)

    def test_numpy_matches_torch(self):
        c2w = np.eye(4)
        c2w[:3, 3] = [0.3, -0.7, 2.0]
        K = np.array([[500.0, 0, 128.0], [0, 520.0, 96.0], [0, 0, 1.0]])
        o, d = pixel_rays(c2w, K, 192, 256)
        # points in front of the camera (OpenCV: +Z forward)
        p_cam = np.array([[0.0, 0.0, 2.0], [0.05, 0.05, 1.5]])
        pts = p_cam @ c2w[:3, :3].T + c2w[:3, 3]
        u, v, z = project(pts, c2w, K)
        for k in range(len(pts)):
            ray_o = o[int(v[k]), int(u[k])]
            dirv = d[int(v[k]), int(u[k])]
            pt = pts[k]
            t = float(np.dot(pt - ray_o, dirv))
            closest = ray_o + t * dirv
            self.assertLess(np.linalg.norm(pt - closest), 5e-3)

    def test_dataset_roundtrip(self):
        try:
            scene = load_scene("data/sword", downscale=4)
        except FileNotFoundError:
            self.skipTest("dataset not generated")
        # camera centres must be at a consistent distance (orbit)
        dist = np.linalg.norm(scene.c2w[:, :3, 3] - scene.center, axis=1)
        self.assertLess(dist.max() / dist.min(), 1.2)


class TestRasterizer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.n = 14
        self.h = self.w = 16
        self.means = torch.rand(self.n, 2) * 16
        a = torch.rand(self.n) * 0.3 + 0.05
        b = (torch.rand(self.n) - 0.5) * 0.1
        c = torch.rand(self.n) * 0.3 + 0.05
        self.conic = torch.stack([a, b, c], -1)
        self.colors = torch.rand(self.n, 3)
        self.opacity = torch.rand(self.n) * 0.9
        self.depth = torch.rand(self.n) * 5 + 1
        self.radius = torch.full((self.n,), 6.0)

    def test_matches_reference(self):
        img, acc = rasterize(self.means, self.conic, self.colors, self.opacity,
                             self.depth, self.radius, self.h, self.w, tile=16,
                             max_per_tile=64, chunk=4)
        ref, ref_acc = rasterize_reference(self.means, self.conic, self.colors,
                                           self.opacity, self.depth, self.radius,
                                           self.h, self.w)
        self.assertLess(float((img - ref).abs().max()), 1e-5)
        self.assertLess(float((acc - ref_acc).abs().max()), 1e-5)

    def test_gradients_match_reference(self):
        target = torch.rand(self.h, self.w, 3)
        m1 = self.means.clone().requires_grad_(True)
        img, _ = rasterize(m1, self.conic, self.colors, self.opacity, self.depth,
                           self.radius, self.h, self.w, tile=16, max_per_tile=64,
                           chunk=4)
        ((img - target) ** 2).mean().backward()

        m2 = self.means.clone().requires_grad_(True)
        ref, _ = rasterize_reference(m2, self.conic, self.colors, self.opacity,
                                     self.depth, self.radius, self.h, self.w)
        ((ref - target) ** 2).mean().backward()
        self.assertLess(float((m1.grad - m2.grad).abs().max()), 1e-6)
        self.assertGreater(float(m1.grad.abs().sum()), 0.0)

    def test_projection_radius_and_frustum_culling(self):
        w2c = torch.eye(4)
        w2c[2, 3] = 0.0
        K = torch.tensor([[100.0, 0, 32.0], [0, 100.0, 32.0], [0, 0, 1.0]])
        means = torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, -4.0], [50.0, 0.0, 4.0]])
        scales = torch.full((3, 3), 0.05)
        quats = torch.tensor([[1.0, 0, 0, 0]] * 3)
        out = project_gaussians(means, scales, quats, w2c, K, 64, 64, near=0.2)
        self.assertTrue(bool(out["valid"][0]))
        self.assertFalse(bool(out["valid"][1]))          # behind the camera
        self.assertFalse(bool(out["valid"][2]))          # outside the frustum
        self.assertGreater(float(out["radius"][0]), 0.0)
        self.assertEqual(float(out["radius"][1]), 0.0)

    def test_empty_scene(self):
        img, acc = rasterize(torch.zeros(0, 2), torch.zeros(0, 3), torch.zeros(0, 3),
                             torch.zeros(0), torch.zeros(0), torch.zeros(0),
                             8, 8, bg=(0.5, 0.5, 0.5))
        self.assertTrue(torch.allclose(img, torch.full((8, 8, 3), 0.5)))
        self.assertLess(float(acc.abs().max()), 1e-6)


class TestHashGrid(unittest.TestCase):
    def test_shape_and_gradients(self):
        from instant_ngp.model import NGPModel
        m = NGPModel((-1, -1, -1), (1, 1, 1), n_levels=8, n_features=2,
                     log2_hash_size=12, base_res=4, max_res=32)
        x = torch.rand(64, 3)
        d = torch.randn(64, 3)
        rgb, sigma = m(x, d)
        self.assertEqual(rgb.shape, (64, 3))
        self.assertEqual(sigma.shape, (64, 1))
        self.assertTrue(bool((sigma >= 0).all()))

        m.encoder.params.grad = None
        (rgb.sum() + sigma.sum()).backward()
        self.assertIsNotNone(m.encoder.params.grad)
        self.assertGreater(float(m.encoder.params.grad.abs().sum()), 0.0)

    def test_distinct_levels_have_distinct_features(self):
        from instant_ngp.model import HashGridEncoder
        enc = HashGridEncoder(n_levels=4, n_features=2, log2_hash_size=10,
                              base_res=4, max_res=32)
        with torch.no_grad():
            enc.params.uniform_(-1e-3, 1e-3)
        x = torch.tensor([[0.1, 0.2, 0.3]])
        f = enc(x)
        self.assertEqual(f.shape, (1, 8))
        # perturbing the input must change the encoding
        g = enc(x + 0.01)
        self.assertGreater(float((f - g).abs().sum()), 0.0)


class TestVolumeRendering(unittest.TestCase):
    def test_constant_density_analytic(self):
        """A slab of constant density must follow the analytic transmittance."""
        from common.volume import integrate

        class Slab(torch.nn.Module):
            def forward(self, xyz, view):
                n = xyz.shape[0]
                return torch.ones(n, 3) * 0.5, torch.ones(n, 1) * 2.0

        o = torch.zeros(1, 3)
        d = torch.tensor([[0.0, 0.0, 1.0]])
        t = torch.linspace(0.0, 1.0, 1024)[None]
        out = integrate(Slab(), o, d, t, bg=torch.zeros(3), last_dist=0.0)
        # alpha is 1 - exp(-2 * 1)
        expected = 1.0 - np.exp(-2.0)
        self.assertAlmostEqual(float(out["acc"]), expected, places=3)

    def test_sample_pdf_inside_bins(self):
        from common.volume import sample_pdf
        bins = torch.linspace(0, 1, 32)[None]
        w = torch.ones(1, 31) * 0.1
        t = sample_pdf(bins, w, 64)
        self.assertTrue(bool((t >= 0).all() and (t <= 1).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
