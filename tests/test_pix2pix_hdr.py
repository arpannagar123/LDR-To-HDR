import cv2
import numpy as np
import pandas as pd
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from sdr_hdr_model import SDRToHDRNet, TARGET_ENCODING, load_trained_model
from train_gm_diffusion import PairedHDRDataset
from train_pix2pix_hdr import (
    PatchDiscriminator,
    make_scaler,
    run_training_epoch,
)


class Pix2PixHDRTests(unittest.TestCase):
    def test_patch_discriminator_returns_patch_logits(self):
        discriminator = PatchDiscriminator(base_channels=8)
        sdr = torch.rand(1, 3, 64, 64)
        hdr = torch.rand_like(sdr)

        logits = discriminator(sdr, hdr)

        self.assertEqual(logits.shape, (1, 1, 6, 6))

    def test_training_step_updates_generator_and_discriminator(self):
        device = torch.device("cpu")
        generator = SDRToHDRNet(channels=(8, 16))
        discriminator = PatchDiscriminator(base_channels=8)
        data = TensorDataset(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64))
        loader = DataLoader(data, batch_size=1)
        generator_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
        discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
        generator_before = next(generator.parameters()).detach().clone()
        discriminator_before = next(discriminator.parameters()).detach().clone()

        generator_loss, l1_loss = run_training_epoch(
            generator,
            discriminator,
            loader,
            generator_optimizer,
            discriminator_optimizer,
            make_scaler(device),
            device,
            lambda_l1=100.0,
            epoch=1,
            total_epochs=1,
        )

        self.assertTrue(torch.isfinite(torch.tensor(generator_loss)))
        self.assertTrue(torch.isfinite(torch.tensor(l1_loss)))
        self.assertFalse(torch.equal(generator_before, next(generator.parameters())))
        self.assertFalse(
            torch.equal(discriminator_before, next(discriminator.parameters()))
        )

    def test_paired_dataset_can_load_with_parallel_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index in range(2):
                sdr_path = root / f"sdr-{index}.png"
                target_path = root / f"target-{index}.npz"
                self.assertTrue(cv2.imwrite(str(sdr_path), np.zeros((64, 64, 3), dtype=np.uint8)))
                np.savez_compressed(
                    target_path,
                    hdr_pq=np.full((64, 64, 3), 0.5, dtype=np.float16),
                )
                rows.append(
                    {
                        "sdr_image": sdr_path.name,
                        "hdr_target": target_path.name,
                        "patch_id": f"frame-{index}_y0_x0",
                    }
                )
            dataset = PairedHDRDataset(
                pd.DataFrame(rows), root, patch_size=64, training=False
            )
            loader = DataLoader(dataset, batch_size=2, num_workers=2)
            sdr, target = next(iter(loader))

        self.assertEqual(tuple(sdr.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(target.shape), (2, 3, 64, 64))

    def test_pix2pix_generator_checkpoint_loads_for_inference(self):
        generator = SDRToHDRNet()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "pix2pix.pt"
            torch.save(
                {
                    "model_state_dict": generator.state_dict(),
                    "model_type": "pix2pix-conditional",
                    "target_encoding": TARGET_ENCODING,
                },
                checkpoint,
            )

            model = load_trained_model(checkpoint, torch.device("cpu"))

        self.assertIsInstance(model, SDRToHDRNet)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
