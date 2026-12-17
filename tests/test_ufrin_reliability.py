"""Tests for reliability metrics and fixed-weight fusion."""

from __future__ import annotations

import unittest

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.ufrin.reliability_analysis import (
    _fusion_prediction,
    _risk_metrics,
)


class ReliabilityMetricTests(unittest.TestCase):
    def test_perfect_uncertainty_ranks_high_errors_first(self) -> None:
        error = np.linspace(0.0, 1.0, 2000)
        metrics = _risk_metrics(error, error)

        self.assertGreater(metrics["spearman"], 0.99)
        self.assertGreater(metrics["pearson"], 0.99)
        self.assertGreater(metrics["auroc_top10"], 0.95)
        self.assertLess(metrics["rmse_50"], metrics["rmse_100"])

    def test_fusion_endpoints_are_b0_and_ufrin(self) -> None:
        ufrin = np.array([1.0, 2.0])
        b0 = np.array([3.0, 4.0])

        self.assertTrue(np.allclose(_fusion_prediction(ufrin, b0, 0.0), b0))
        self.assertTrue(np.allclose(_fusion_prediction(ufrin, b0, 1.0), ufrin))
        self.assertTrue(np.allclose(_fusion_prediction(ufrin, b0, 0.5), 0.5 * (ufrin + b0)))


if __name__ == "__main__":
    unittest.main()
