import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import app


class AppModelReloadTests(unittest.TestCase):
    def test_checkpoint_replacement_reloads_model_once(self):
        original_model = app.MODEL
        original_mtime = app.MODEL_MTIME_NS
        first_model = object()
        second_model = object()

        try:
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "model.pt"
                checkpoint.write_bytes(b"first")
                with (
                    mock.patch.object(app, "MODEL_PATH", checkpoint),
                    mock.patch.object(
                        app,
                        "load_trained_model",
                        side_effect=[first_model, second_model],
                    ) as load_model,
                ):
                    app.MODEL = None
                    app.MODEL_MTIME_NS = None
                    self.assertIs(app.get_model(), first_model)
                    self.assertIs(app.get_model(), first_model)
                    self.assertEqual(load_model.call_count, 1)

                    stat = checkpoint.stat()
                    os.utime(
                        checkpoint,
                        ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000),
                    )
                    self.assertIs(app.get_model(), second_model)
                    self.assertEqual(load_model.call_count, 2)
        finally:
            app.MODEL = original_model
            app.MODEL_MTIME_NS = original_mtime

    def test_pix2pix_checkpoint_is_loaded_separately(self):
        original_model = app.PIX2PIX_MODEL
        original_mtime = app.PIX2PIX_MODEL_MTIME_NS
        original_supervised_model = app.MODEL
        trained_model = object()

        try:
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "pix2pix.pt"
                checkpoint.write_bytes(b"pix2pix")
                with (
                    mock.patch.object(app, "PIX2PIX_MODEL_PATH", checkpoint),
                    mock.patch.object(
                        app,
                        "load_trained_model",
                        return_value=trained_model,
                    ) as load_model,
                ):
                    app.PIX2PIX_MODEL = None
                    app.PIX2PIX_MODEL_MTIME_NS = None
                    self.assertIs(app.get_model("pix2pix"), trained_model)
                    self.assertIs(app.get_model("pix2pix"), trained_model)
                    load_model.assert_called_once_with(checkpoint, app.DEVICE)
                    self.assertIs(app.MODEL, original_supervised_model)
        finally:
            app.PIX2PIX_MODEL = original_model
            app.PIX2PIX_MODEL_MTIME_NS = original_mtime

    def test_diffusion_checkpoint_is_loaded_separately(self):
        original_model = app.DIFFUSION_MODEL
        original_mtime = app.DIFFUSION_MODEL_MTIME_NS
        original_supervised_model = app.MODEL
        trained_model = object()

        try:
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "diffusion.pt"
                checkpoint.write_bytes(b"diffusion")
                with (
                    mock.patch.object(app, "DIFFUSION_MODEL_PATH", checkpoint),
                    mock.patch.object(
                        app,
                        "load_trained_model",
                        return_value=trained_model,
                    ) as load_model,
                ):
                    app.DIFFUSION_MODEL = None
                    app.DIFFUSION_MODEL_MTIME_NS = None
                    self.assertIs(app.get_model("diffusion"), trained_model)
                    self.assertIs(app.get_model("diffusion"), trained_model)
                    load_model.assert_called_once_with(checkpoint, app.DEVICE)
                    self.assertIs(app.MODEL, original_supervised_model)
        finally:
            app.DIFFUSION_MODEL = original_model
            app.DIFFUSION_MODEL_MTIME_NS = original_mtime


if __name__ == "__main__":
    unittest.main()
