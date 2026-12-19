import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from diffusion_hdr_model import (
    ConditionalDiffusionUNet,
    cosine_alpha_cumprod,
)
from sdr_hdr_model import TARGET_ENCODING, load_trained_model, predict_hdr_pq
from train_diffusion_hdr import (
    evaluate_pq_l1,
    make_scaler,
    run_epoch,
    save_checkpoint,
)


class ConditionalDiffusionTests(unittest.TestCase):
    def test_cosine_schedule_is_finite_and_decreases(self):
        alpha_cumprod = cosine_alpha_cumprod(100)

        self.assertEqual(alpha_cumprod.shape, (100,))
        self.assertTrue(torch.isfinite(alpha_cumprod).all())
        self.assertTrue(torch.all(alpha_cumprod[1:] < alpha_cumprod[:-1]))

    def test_training_step_updates_conditional_denoiser(self):
        device = torch.device("cpu")
        model = ConditionalDiffusionUNet(channels=(8, 16))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        images = torch.rand(1, 3, 32, 32)
        loader = DataLoader(TensorDataset(images, torch.rand_like(images)))
        before = next(model.parameters()).detach().clone()

        loss = run_epoch(
            model,
            loader,
            optimizer,
            make_scaler(device),
            cosine_alpha_cumprod(device=device),
            device,
            "Train",
        )

        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, next(model.parameters())))

    def test_quality_validation_uses_reproducible_pq_l1(self):
        device = torch.device("cpu")
        model = ConditionalDiffusionUNet(channels=(8, 16))
        image = torch.rand(1, 3, 32, 32)
        loader = DataLoader(TensorDataset(image, torch.rand_like(image)))
        alpha_cumprod = cosine_alpha_cumprod(16)

        first = evaluate_pq_l1(
            model, loader, alpha_cumprod, device, max_samples=1, sampling_steps=2
        )
        second = evaluate_pq_l1(
            model, loader, alpha_cumprod, device, max_samples=1, sampling_steps=2
        )

        self.assertTrue(np.isfinite(first))
        self.assertAlmostEqual(first, second, places=6)

    def test_diffusion_checkpoint_loads_and_runs_tiled_sampling(self):
        model = ConditionalDiffusionUNet(channels=(8, 16))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "diffusion.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_channels": model.channels,
                    "model_type": "conditional-diffusion",
                    "target_encoding": TARGET_ENCODING,
                    "diffusion_timesteps": 16,
                },
                checkpoint,
            )
            loaded_model = load_trained_model(checkpoint, torch.device("cpu"))
            image = np.random.default_rng(42).random((19, 23, 3), dtype=np.float32)
            prediction = predict_hdr_pq(
                loaded_model,
                image,
                torch.device("cpu"),
                tile_size=32,
                overlap=8,
                diffusion_steps=2,
            )

        self.assertEqual(prediction.shape, image.shape)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertGreaterEqual(float(prediction.min()), 0)
        self.assertLessEqual(float(prediction.max()), 1)

    def test_diffusion_checkpoint_metadata_is_saved(self):
        model = ConditionalDiffusionUNet(channels=(8, 16))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, model, epoch=3, validation_l1=0.25)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

        self.assertEqual(saved["model_type"], "conditional-diffusion")
        self.assertEqual(saved["model_channels"], (8, 16))
        self.assertEqual(saved["diffusion_timesteps"], 1000)
        self.assertEqual(saved["epoch"], 3)
        self.assertEqual(saved["validation_l1"], 0.25)


if __name__ == "__main__":
    unittest.main()
