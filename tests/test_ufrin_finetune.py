"""Smoke tests for U-FRIN Hard-mask FT checkpoint initialization and selection."""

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

from experiments.ufrin.data import ExternalRecord, make_external_eval_samples
from experiments.ufrin.finetune import FineTuneSettings, fine_tune_external
from experiments.ufrin.hard_masks import HardMaskSampler
from experiments.ufrin.model import UFRIN, UFRINConfig
from trustfill.interface import MASK_KINDS


class FineTuneSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(os.environ.get("UFRIN_TEST_TMP") or tempfile.gettempdir())
        self.root = root / f"ufrin_ft_{os.getpid()}_{id(self)}"
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _templates(self, size: int = 128) -> dict[str, list[np.ndarray]]:
        templates: dict[str, list[np.ndarray]] = {}
        for index, kind in enumerate(MASK_KINDS):
            mask = np.zeros((size, size), dtype=bool)
            mask[index : index + 2, : size // 3] = True
            templates[kind] = [mask]
        return templates

    def _record(self, index: int) -> ExternalRecord:
        rng = np.random.default_rng(index)
        path = self.root / f"image_{index}.npz"
        image = rng.normal(size=(128, 128)).astype(np.float32)
        image += np.linspace(0, 1, 128, dtype=np.float32)[None, :]
        np.savez_compressed(path, height_nm=image)
        return ExternalRecord(
            id=f"image_{index}",
            parent_id=f"parent_{index}",
            dataset="afMLevel",
            role="base",
            path=path,
        )

    def test_finetune_loads_base_checkpoint_and_saves_candidates(self) -> None:
        records = [self._record(0), self._record(1), self._record(2)]
        templates = self._templates()
        val_samples = make_external_eval_samples([records[2]], templates)
        config = UFRINConfig(base_channels=4)
        model = UFRIN(config)
        base_run = self.root / "base"
        base_run.mkdir()
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": 50,
                "val_loss": -0.2,
                "model_config": config.to_dict(),
            },
            base_run / "best.pt",
        )
        (base_run / "run_config.json").write_text(
            json.dumps({"model_config": config.to_dict()}), encoding="utf-8"
        )
        sampler = HardMaskSampler(templates, cutoff_mode="actual")
        settings = FineTuneSettings(
            epochs=1,
            batch_size=1,
            learning_rate=1.0e-4,
            min_learning_rate=1.0e-5,
            eval_every=1,
            seed=0,
        )
        out_dir = self.root / "hardmask_ft"

        result = fine_tune_external(
            base_run,
            records[:2],
            val_samples,
            sampler,
            config,
            settings,
            out_dir,
            split_info={"val": ["image_2"]},
            device="cpu",
        )

        self.assertIn(result["best_epoch"], {0, 1})
        self.assertTrue(np.isfinite(result["best_hard_j"]))
        self.assertTrue((out_dir / "candidates" / "epoch_000.pt").is_file())
        self.assertTrue((out_dir / "candidates" / "epoch_001.pt").is_file())
        self.assertTrue((out_dir / "best.pt").is_file())
        self.assertTrue((out_dir / "candidate_metrics.csv").is_file())
        config_record = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config_record["init_checkpoint"], str(base_run / "best.pt"))
        self.assertEqual(config_record["training"]["epochs"], 1)
        self.assertEqual(config_record["cutoff_mode"], "actual")


if __name__ == "__main__":
    unittest.main()
