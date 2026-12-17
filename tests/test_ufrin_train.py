"""Smoke test for the U-FRIN training loop and checkpoint files."""

from __future__ import annotations

import csv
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
from experiments.ufrin.model import UFRINConfig
from experiments.ufrin.train import TrainingSettings, train_external


def _templates(size: int) -> dict[str, list[np.ndarray]]:
    templates = {}
    for index, kind in enumerate(
        ("scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff")
    ):
        mask = np.zeros((size, size), dtype=bool)
        mask[index : index + 2, : size // 2] = True
        templates[kind] = [mask]
    return templates


class TrainSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(os.environ.get("UFRIN_TEST_TMP") or tempfile.gettempdir())
        self.root = root / f"ufrin_train_{os.getpid()}_{id(self)}"
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_two_epochs_save_checkpoints_and_history(self) -> None:
        rng = np.random.default_rng(1)
        records = []
        for index in range(3):
            path = self.root / f"image_{index}.npz"
            image = rng.normal(size=(32, 32)).astype(np.float32)
            image += np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :]
            np.savez_compressed(path, height_nm=image)
            records.append(
                ExternalRecord(
                    id=f"image_{index}",
                    parent_id=f"parent_{index}",
                    dataset="afMLevel",
                    role="base",
                    path=path,
                )
            )
        templates = _templates(size=32)
        val_samples = make_external_eval_samples([records[2]], templates)
        split_info = {
            "val_groups": ["group_val"],
            "train": [record.id for record in records[:2]],
            "val": [records[2].id],
        }
        settings = TrainingSettings(
            epochs=2,
            batch_size=2,
            learning_rate=1.0e-3,
            patience=10,
            seed=0,
            limit_train=2,
        )
        out_dir = self.root / "run"

        result = train_external(
            records[:2],
            val_samples,
            templates,
            UFRINConfig(base_channels=8),
            settings,
            out_dir,
            split_info=split_info,
            device="cpu",
        )

        for name in ("best.pt", "last.pt", "run_config.json", "split.json", "history.csv"):
            self.assertTrue((out_dir / name).is_file(), name)
        self.assertTrue(np.isfinite(result["best_val_loss"]))
        self.assertEqual(len(result["history"]), 2)

        with (out_dir / "history.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertTrue(np.isfinite(float(row["train_loss"])))
            self.assertTrue(np.isfinite(float(row["val_loss"])))

        payload = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["n_train_records"], 2)
        self.assertEqual(payload["training"]["epochs"], 2)
        self.assertEqual(payload["split"]["val"], ["image_2"])
        checkpoint = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
        self.assertIn("model", checkpoint)
        self.assertIn("val_loss", checkpoint)


if __name__ == "__main__":
    unittest.main()
