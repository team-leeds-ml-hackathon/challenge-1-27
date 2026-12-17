"""Tests for the target and external self-supervised evaluation wrappers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from experiments.ufrin.evaluate import (
    evaluate_external_validation,
    evaluate_target_self_supervised,
)
from experiments.ufrin.model import UFRIN, UFRINConfig
from trustfill.interface import MASK_KINDS, ImageInfo, Sample
from trustfill.local_scoring import image_fold


def _image_ids_by_fold() -> tuple[str, str]:
    identifiers = [f"image_{index:03d}" for index in range(200)]
    one = next(identifier for identifier in identifiers if image_fold(identifier) == 0)
    two = next(identifier for identifier in identifiers if image_fold(identifier) == 1)
    return one, two


class EvaluationWrappersTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(os.environ.get("UFRIN_TEST_TMP") or tempfile.gettempdir())
        self.root = root / f"ufrin_eval_{os.getpid()}_{id(self)}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        config = UFRINConfig(base_channels=8)
        model = UFRIN(config)
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": 1,
                "val_loss": 0.0,
                "model_config": config.to_dict(),
            },
            self.run_dir / "best.pt",
        )
        (self.run_dir / "run_config.json").write_text(
            json.dumps({"model_config": config.to_dict()}), encoding="utf-8"
        )
        self.samples = self._make_samples()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _make_samples(self) -> list[Sample]:
        fold0, fold1 = _image_ids_by_fold()
        rng = np.random.default_rng(0)
        samples = []
        for image_id in (fold0, fold1):
            truth = rng.normal(size=(16, 16))
            for kind in MASK_KINDS:
                mask = np.zeros((16, 16), dtype=bool)
                mask[2:7, 1:13] = True
                masked = truth.copy()
                masked[mask] = np.nan
                info = ImageInfo(
                    dataset="topography",
                    image_id=image_id,
                    mask_kind=kind,
                    missing_fraction=float(mask.mean()),
                    seed=0,
                )
                samples.append(
                    Sample(
                        masked_image=masked,
                        mask=mask,
                        info=info,
                        truth=truth,
                        eval_mask=mask,
                    )
                )
        return samples

    def test_writes_per_kind_metrics_and_calibration(self) -> None:
        result = evaluate_target_self_supervised(
            self.run_dir,
            self.samples,
            device="cpu",
            out_dir=self.run_dir,
        )

        metrics_path = Path(result["metrics_csv"])
        calibration_path = Path(result["calibration_json"])
        self.assertTrue(metrics_path.is_file())
        self.assertTrue(calibration_path.is_file())
        metrics = pd.read_csv(metrics_path)
        self.assertEqual(set(metrics["calibration"]), {"raw", "two_fold"})
        self.assertTrue(set(MASK_KINDS).issubset(set(metrics["mask_kind"])))
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.assertEqual(set(calibration["scale_per_kind"]), set(MASK_KINDS))
        self.assertTrue(all(value > 0 for value in calibration["scale_per_kind"].values()))

    def test_external_metrics_are_written(self) -> None:
        result = evaluate_external_validation(
            self.run_dir,
            self.samples,
            device="cpu",
            out_dir=self.run_dir,
        )
        metrics_path = Path(result["metrics_csv"])
        self.assertTrue(metrics_path.is_file())
        metrics = pd.read_csv(metrics_path)
        self.assertTrue(set(MASK_KINDS).issubset(set(metrics["mask_kind"])))


if __name__ == "__main__":
    unittest.main()
