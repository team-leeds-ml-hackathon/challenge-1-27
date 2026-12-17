"""Tests for the harmonic-fill baseline."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.ufrin.harmonic import harmonic_fill


class HarmonicFillTests(unittest.TestCase):
    def test_constant_image_is_preserved(self) -> None:
        image = np.full((32, 32), 2.5, dtype=float)
        mask = np.zeros((32, 32), dtype=bool)
        mask[-8:, :] = True

        filled = harmonic_fill(image, mask)

        self.assertTrue(np.allclose(filled[~mask], image[~mask]))
        self.assertTrue(np.allclose(filled[mask], 2.5, atol=1e-8))

    def test_observed_pixels_are_restored(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.normal(size=(32, 32))
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:20, 4:26] = True

        filled = harmonic_fill(image, mask)

        self.assertTrue(np.array_equal(filled[~mask], image[~mask]))
        self.assertTrue(np.isfinite(filled[mask]).all())

    def test_empty_mask_returns_the_image(self) -> None:
        image = np.arange(16, dtype=float).reshape(4, 4)
        mask = np.zeros((4, 4), dtype=bool)

        filled = harmonic_fill(image, mask)

        self.assertTrue(np.array_equal(filled, image))


if __name__ == "__main__":
    unittest.main()
