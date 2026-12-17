"""Tests for the external AFM grouping and mask utilities of U-FRIN."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.ufrin import data as ufrin_data


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(os.environ.get("UFRIN_TEST_TMP") or tempfile.gettempdir())
        self.root = root / f"ufrin_data_{os.getpid()}_{id(self)}"
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class ExternalRecordTests(_TempDirCase):
    def test_load_external_records_skips_missing_files(self) -> None:
        npz = self.root / "npz"
        npz.mkdir()
        for name in ("keep", "drop"):
            np.savez_compressed(npz / f"{name}.npz", height_nm=np.ones((8, 8), np.float32))
        manifest = [
            {
                "id": "keep",
                "parent_id": "parent",
                "dataset": "afMLevel",
                "role": "base",
                "npz": "keep.npz",
            },
            {
                "id": "drop",
                "parent_id": "parent",
                "dataset": "afMLevel",
                "role": "base",
                "npz": "drop.npz",
            },
        ]
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (npz / "drop.npz").unlink()

        records = ufrin_data.load_external_records(self.root)

        self.assertEqual([record.id for record in records], ["keep"])
        self.assertEqual(records[0].parent_id, "parent")
        self.assertEqual(records[0].path, npz / "keep.npz")

    def test_initial_groups_keep_contiguous_frames_together(self) -> None:
        records = [
            ufrin_data.ExternalRecord("a", "train_levelled_0001", "afMLevel", "base", Path("a")),
            ufrin_data.ExternalRecord("b", "train_levelled_0002", "afMLevel", "base", Path("b")),
            ufrin_data.ExternalRecord("c", "train_levelled_0004", "afMLevel", "base", Path("c")),
            ufrin_data.ExternalRecord(
                "d", "Rajan2025__Main__Fig1__1a__TiSe2_15min", "Rajan2025-TiSe2", "base", Path("d")
            ),
            ufrin_data.ExternalRecord(
                "e", "Rajan2025__Main__Fig1__1a__TiSe2_30min", "Rajan2025-TiSe2", "base", Path("e")
            ),
            ufrin_data.ExternalRecord(
                "f", "Rajan2025__Main__Fig1__1b__TiSe2_15min", "Rajan2025-TiSe2", "base", Path("f")
            ),
        ]

        groups = ufrin_data.initial_group_labels(records)

        self.assertEqual(groups["train_levelled_0001"], groups["train_levelled_0002"])
        self.assertNotEqual(groups["train_levelled_0001"], groups["train_levelled_0004"])
        self.assertEqual(
            groups["Rajan2025__Main__Fig1__1a__TiSe2_15min"],
            groups["Rajan2025__Main__Fig1__1a__TiSe2_30min"],
        )
        self.assertNotEqual(
            groups["Rajan2025__Main__Fig1__1a__TiSe2_15min"],
            groups["Rajan2025__Main__Fig1__1b__TiSe2_15min"],
        )

    def test_near_duplicate_groups_merge_only_similar_images(self) -> None:
        rng = np.random.default_rng(0)
        first = rng.normal(size=(64, 64))
        second = first + 0.01 * rng.normal(size=(64, 64))
        third = rng.normal(size=(64, 64))

        groups = ufrin_data.near_duplicate_groups(
            {"first": [first], "second": [second], "third": [third]}, threshold=0.95
        )

        self.assertEqual(groups["first"], groups["second"])
        self.assertNotEqual(groups["first"], groups["third"])

    def test_split_keeps_val_groups_whole(self) -> None:
        records = [
            ufrin_data.ExternalRecord("base_train", "p_train", "afMLevel", "base", Path("a")),
            ufrin_data.ExternalRecord("aug_train", "p_train", "afMLevel", "augmentation", Path("b")),
            ufrin_data.ExternalRecord("base_val", "p_val", "afMLevel", "base", Path("c")),
            ufrin_data.ExternalRecord("aug_val", "p_val", "afMLevel", "augmentation", Path("d")),
        ]
        groups = {"p_train": "group_train", "p_val": "group_val"}
        split = ufrin_data.split_external_records(
            records, groups, val_anchors=("p_val",)
        )

        self.assertEqual(split.val_groups, ("group_val",))
        self.assertEqual([record.id for record in split.val], ["base_val"])
        self.assertEqual(
            sorted(record.id for record in split.train), ["aug_train", "base_train"]
        )


class MaskAndNormalisationTests(_TempDirCase):
    def test_cutoff_mask_never_flips_vertically(self) -> None:
        mask = np.zeros((8, 8), dtype=bool)
        mask[-1, 0] = True
        mask[-2, 3] = True
        for seed in range(20):
            augmented = ufrin_data.augment_mask(mask, "cutoff", np.random.default_rng(seed))
            self.assertTrue(np.array_equal(augmented, mask) or np.array_equal(augmented, np.fliplr(mask)))
            self.assertFalse(augmented[:4].any())

        mask_other = mask.copy()
        seen_vertical = False
        for seed in range(20):
            augmented = ufrin_data.augment_mask(mask_other, "lakes", np.random.default_rng(seed))
            seen_vertical = seen_vertical or bool(augmented[0, 0])
        self.assertTrue(seen_vertical)

    def test_robust_normalise_ignores_masked_pixels(self) -> None:
        clean = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        with_holes = clean.copy()
        with_holes[0, 0] = 1.0e6
        mask = np.zeros_like(clean, dtype=bool)
        mask[0, 0] = True

        norm_clean, med_clean, scale_clean = ufrin_data.robust_normalise(clean, mask)
        norm_holes, med_holes, scale_holes = ufrin_data.robust_normalise(with_holes, mask)

        self.assertEqual(med_clean, med_holes)
        self.assertEqual(scale_clean, scale_holes)
        self.assertTrue(np.allclose(norm_clean[~mask], norm_holes[~mask]))

    def test_normalisation_scale_does_not_collapse_on_large_features(self) -> None:
        rng = np.random.default_rng(0)
        values = rng.normal(size=1000)
        values[:200] = -100.0
        image = values.reshape(20, 50)
        mask = np.zeros_like(image, dtype=bool)

        _normalised, _centre, scale = ufrin_data.robust_normalise(image, mask)

        self.assertGreater(scale, 10.0)

    def test_eval_samples_expose_truth_and_masked_pixels(self) -> None:
        image = np.arange(16, dtype=np.float32).reshape(4, 4)
        path = self.root / "one.npz"
        np.savez_compressed(path, height_nm=image)
        record = ufrin_data.ExternalRecord("img", "parent", "afMLevel", "base", path)
        templates = {
            kind: [np.eye(4, dtype=bool)]
            for kind in ("scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff")
        }

        samples = ufrin_data.make_external_eval_samples([record], templates)

        self.assertEqual(len(samples), 6)
        sample = samples[0]
        self.assertEqual(sample.info.mask_kind, "scan_lines")
        self.assertTrue(np.isnan(sample.masked_image).sum() > 0)
        self.assertTrue(np.array_equal(sample.truth, image))
        self.assertTrue(np.array_equal(sample.eval_mask, np.eye(4, dtype=bool)))

    def test_mask_templates_are_deduplicated_across_datasets(self) -> None:
        mask = np.eye(4, dtype=bool)
        fake_data = {
            "one": {"a": {"mask": mask.copy()}},
            "two": {"b": {"mask": mask.copy()}},
        }
        fake_manifests = {
            "one": {"a": {"mask_kind": "dropped_pixels"}},
            "two": {"b": {"mask_kind": "dropped_pixels"}},
        }
        loaded = {
            "one": (fake_data["one"], fake_manifests["one"]),
            "two": (fake_data["two"], fake_manifests["two"]),
        }

        templates = ufrin_data.mask_templates_from_loaded(loaded)

        self.assertEqual(len(templates["dropped_pixels"]), 1)
        for kind in ("scan_lines", "random_lines", "lakes", "blobs", "cutoff"):
            self.assertEqual(templates[kind], [])


if __name__ == "__main__":
    unittest.main()
