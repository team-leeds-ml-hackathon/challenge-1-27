"""Tests for checkpoint loading and the U-FRIN Prediction interface."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.ufrin.model import UFRIN, UFRINConfig
from experiments.ufrin.predict import load_predictor
from trustfill.interface import MASK_KINDS, ImageInfo


class PredictorTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(os.environ.get("UFRIN_TEST_TMP") or tempfile.gettempdir())
        self.root = root / f"ufrin_predict_{os.getpid()}_{id(self)}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.config = UFRINConfig(base_channels=8)
        model = UFRIN(self.config)
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": 1,
                "val_loss": 0.0,
                "model_config": self.config.to_dict(),
            },
            self.run_dir / "best.pt",
        )
        (self.run_dir / "run_config.json").write_text(
            json.dumps({"model_config": self.config.to_dict()}), encoding="utf-8"
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _input(self) -> tuple[np.ndarray, np.ndarray, ImageInfo]:
        rng = np.random.default_rng(0)
        image = rng.normal(size=(32, 32)).astype(np.float64)
        mask = np.zeros((32, 32), dtype=bool)
        mask[20:28, 4:20] = True
        masked = image.copy()
        masked[mask] = np.nan
        info = ImageInfo(
            dataset="afm_height",
            image_id="image",
            mask_kind="cutoff",
            missing_fraction=float(mask.mean()),
            seed=0,
        )
        return masked, mask, info

    def test_load_and_predict_preserves_observed_pixels(self) -> None:
        predictor = load_predictor(self.run_dir, device="cpu")
        masked, mask, info = self._input()
        before = masked.copy()

        prediction = predictor(masked, mask, info=info)

        self.assertEqual(prediction.mean.shape, mask.shape)
        self.assertEqual(prediction.std.shape, mask.shape)
        self.assertTrue(np.isfinite(prediction.mean[~mask]).all())
        self.assertTrue(np.isfinite(prediction.mean[mask]).all())
        self.assertTrue(np.isfinite(prediction.std[mask]).all())
        self.assertTrue(np.all(prediction.std[mask] > 0))
        self.assertTrue(np.all(prediction.std[~mask] == 0))
        self.assertTrue(np.allclose(prediction.mean[~mask], masked[~mask]))
        self.assertTrue(np.array_equal(np.isnan(masked), np.isnan(before)))

    def test_calibration_scales_only_the_uncertainty(self) -> None:
        raw = load_predictor(self.run_dir, device="cpu")
        scaled = load_predictor(
            self.run_dir,
            device="cpu",
            calibration={kind: 2.0 for kind in MASK_KINDS},
        )
        masked, mask, info = self._input()
        first = raw(masked, mask, info=info)
        second = scaled(masked, mask, info=info)

        self.assertTrue(np.allclose(first.mean, second.mean))
        self.assertTrue(np.allclose(second.std[mask], 2.0 * first.std[mask]))
        self.assertTrue(np.allclose(second.std[~mask], 0.0))


if __name__ == "__main__":
    unittest.main()
