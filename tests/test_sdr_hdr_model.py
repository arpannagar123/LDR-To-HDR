import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sdr_hdr_model import load_trained_model, predict_hdr_pq


class ConstantHDRModel(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.full_like(image, 0.5)


class SDRToHDRModelTests(unittest.TestCase):
    def test_tiled_prediction_preserves_shape_and_pq_range(self):
        image = np.random.default_rng(42).random((97, 81, 3), dtype=np.float32)
        prediction = predict_hdr_pq(
            ConstantHDRModel(),
            image,
            torch.device("cpu"),
            tile_size=64,
            overlap=16,
        )
        self.assertEqual(prediction.shape, image.shape)
        self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_allclose(prediction, 0.5, atol=1e-6)

    def test_old_gain_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "old-model.pt"
            torch.save(
                {"target_encoding": "legacy-gain-map", "model_state_dict": {}},
                checkpoint,
            )
            with self.assertRaisesRegex(ValueError, "target encoding is incompatible"):
                load_trained_model(checkpoint, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
