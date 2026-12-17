"""Tests for the directionally stratified cutoff benchmark."""

from __future__ import annotations

import unittest

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.ufrin.directional_benchmark import (
    directional_diagnostics,
    evaluate_prediction,
    predict_boundary_row,
    predict_column_trend,
    predict_normalized_convolution,
    predict_robust_plane,
)


def _mask(size: int, depth: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    mask[-depth:, :] = True
    return mask


class CutoffBaselineTests(unittest.TestCase):
    def test_boundary_row_extends_the_last_visible_row(self) -> None:
        image = np.arange(64 * 64, dtype=float).reshape(64, 64)
        mask = _mask(64, 16)

        prediction = predict_boundary_row(image, mask)

        self.assertTrue(np.allclose(prediction[:-16], image[:-16]))
        self.assertTrue(np.allclose(prediction[-16:], image[-17]))

    def test_column_trend_recovers_a_linear_vertical_field(self) -> None:
        y = np.arange(64, dtype=float)[:, None]
        x = np.arange(64, dtype=float)[None, :]
        image = 3.0 * y + 0.2 * x + 5.0
        mask = _mask(64, 16)

        prediction = predict_column_trend(image, mask, window=32)

        self.assertTrue(np.allclose(prediction, image, atol=1e-8))

    def test_robust_plane_recovers_a_planar_field(self) -> None:
        y = np.linspace(-1.0, 1.0, 64)[:, None]
        x = np.linspace(-1.0, 1.0, 64)[None, :]
        image = 1.5 + 2.0 * x + 3.0 * y
        mask = _mask(64, 16)

        prediction = predict_robust_plane(image, mask, window=32, degree=1)

        self.assertTrue(np.allclose(prediction, image, atol=1e-6))

    def test_normalized_convolution_constant_field_stays_constant(self) -> None:
        image = np.full((64, 64), 2.5, dtype=float)
        mask = _mask(64, 16)

        prediction = predict_normalized_convolution(image, mask)

        self.assertTrue(np.allclose(prediction[~mask], 2.5))
        self.assertTrue(np.allclose(prediction[mask], 2.5, atol=1e-6))


class DirectionalDiagnosticsTests(unittest.TestCase):
    def test_vertical_peak_is_detected_for_a_vertical_periodic_field(self) -> None:
        length = 256
        wavelength = 16.0
        y = np.arange(length, dtype=float)
        image = np.sin(2.0 * np.pi * y / wavelength)[:, None] * np.ones((1, length))
        mask = _mask(length, 32)

        diagnostics = directional_diagnostics(image, mask)

        self.assertAlmostEqual(diagnostics["vertical_peak_wavelength_px"], wavelength, delta=0.75)
        self.assertGreater(diagnostics["vertical_peak_strength"], 1.0)
        self.assertGreater(diagnostics["vertical_stability"], 0.8)

    def test_exact_reconstruction_has_perfect_metrics(self) -> None:
        rng = np.random.default_rng(0)
        truth = rng.normal(size=(64, 64))
        prediction = truth.copy()
        mask = _mask(64, 16)

        metrics = evaluate_prediction(truth, prediction, mask)

        self.assertAlmostEqual(metrics["nrmse"], 0.0, places=12)
        self.assertAlmostEqual(metrics["pearson"], 1.0, places=12)
        self.assertAlmostEqual(metrics["ssim"], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
