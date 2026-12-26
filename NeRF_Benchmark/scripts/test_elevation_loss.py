"""CPU checks for the vertical RGB loss. No training or dataset access."""

import unittest
from types import SimpleNamespace

import torch

import elevation_loss as loss


class RowLossTests(unittest.TestCase):
    def test_opposite_directions(self):
        rows = torch.arange(153)
        low = SimpleNamespace(split="newcap_v1", row_bias=0.5)
        high = SimpleNamespace(split="newcap_v2", row_bias=0.5)
        top = loss.training_weights(low, rows, 153)
        bottom = loss.training_weights(high, rows, 153)
        self.assertTrue((top[:-1] > top[1:]).all())
        torch.testing.assert_close(top, bottom.flip(0))
        torch.testing.assert_close(top.mean(), torch.tensor(1.0))
        low.row_bias = -0.5
        torch.testing.assert_close(loss.training_weights(low, rows, 153), bottom)

    def test_nonuniform_sampling(self):
        rows = torch.tensor([0, 0, 0, 8, 23, 127])
        weights = loss.row_weights(rows, 128, 0.5)
        torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
        self.assertTrue((weights > 0).all())
        torch.testing.assert_close(loss.row_weights(rows, 128, 0), torch.ones(6))

    def test_image_and_flat_rays_agree(self):
        error = torch.arange(45).float().reshape(3, 5, 3)
        image = loss.row_weights(torch.arange(5), 5, 0.5)
        rays = loss.row_weights(torch.arange(15) // 3, 5, 0.5)
        torch.testing.assert_close(
            (error * image[None, :, None]).mean(),
            (error.permute(1, 2, 0).reshape(-1, 3) * rays[:, None]).mean(),
        )


if __name__ == "__main__":
    unittest.main()
