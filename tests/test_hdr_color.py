import unittest

import numpy as np

from hdr_color import (
    linear_to_srgb,
    pq_rec2020_to_linear_srgb,
    pq_to_nits,
    srgb_to_linear,
    tone_map_for_sdr,
)


class HDRColorTests(unittest.TestCase):
    def test_pq_reference_values_decode_to_nits(self):
        codes = np.array([0.0, 0.5080784, 0.7518271, 1.0], dtype=np.float32)
        expected = np.array([0.0, 100.0, 1000.0, 10000.0], dtype=np.float32)
        np.testing.assert_allclose(pq_to_nits(codes), expected, atol=1.0)

    def test_neutral_rec2020_pq_decodes_to_neutral_linear_srgb(self):
        pq_100_nits = np.full((1, 1, 3), 0.5080784, dtype=np.float32)
        linear_srgb = pq_rec2020_to_linear_srgb(pq_100_nits)
        np.testing.assert_allclose(linear_srgb, 1.0, atol=1e-4)

    def test_srgb_transfer_functions_are_inverses(self):
        srgb = np.array([0.0, 0.01, 0.18, 0.5, 1.0], dtype=np.float32)
        np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(srgb)), srgb, atol=1e-5)

    def test_sdr_preview_preserves_midtone_and_compresses_highlights(self):
        linear_rgb = np.array([[[0.4, 0.4, 0.4], [4.0, 4.0, 4.0]]], dtype=np.float32)
        preview = tone_map_for_sdr(linear_rgb)
        self.assertTrue(np.all(preview[0, 0] < preview[0, 1]))
        self.assertTrue(np.all(preview[0, 1] <= 1.0))
        np.testing.assert_allclose(
            preview[0, 0],
            linear_to_srgb(np.full(3, 0.4, dtype=np.float32)),
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
