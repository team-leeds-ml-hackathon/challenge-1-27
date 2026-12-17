"""Tests for the hard-mask sampling used by U-FRIN Hard-mask FT."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from experiments.ufrin.hard_masks import (
    DEFAULT_FINETUNE_PROBABILITIES,
    HardMaskSampler,
    actual_cutoff_depth,
    make_cutoff_mask,
)
from trustfill.interface import MASK_KINDS


def _templates(size: int = 64) -> dict[str, list[np.ndarray]]:
    templates: dict[str, list[np.ndarray]] = {}
    for index, kind in enumerate(MASK_KINDS):
        mask = np.zeros((size, size), dtype=bool)
        mask[index : index + 2, : size // 3] = True
        templates[kind] = [mask]
    # One deep lake and one shallow lake for the depth-stratified sampler.
    yy, xx = np.ogrid[:size, :size]
    deep = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 3) ** 2
    shallow = np.zeros((size, size), dtype=bool)
    shallow[size // 2 : size // 2 + 3, size // 2 : size // 2 + 3] = True
    templates["lakes"] = [deep, shallow]
    return templates


class CutoffDepthTests(unittest.TestCase):
    def test_actual_depth_policy_matches_the_real_cutoff_band(self) -> None:
        rng = np.random.default_rng(0)
        depths = np.array([actual_cutoff_depth(rng) for _ in range(10000)])

        self.assertGreaterEqual(int(depths.min()), 65)
        self.assertLessEqual(int(depths.max()), 96)
        self.assertAlmostEqual(float(np.mean(depths == 77)), 0.60, delta=0.03)
        self.assertAlmostEqual(float(np.mean((depths >= 65) & (depths <= 76))), 0.20, delta=0.03)
        self.assertAlmostEqual(float(np.mean((depths >= 78) & (depths <= 96))), 0.20, delta=0.03)

    def test_cutoff_mask_marks_only_the_bottom_rows(self) -> None:
        mask = make_cutoff_mask(32, 32, 10)

        self.assertEqual(mask.shape, (32, 32))
        self.assertTrue(mask[-10:].all())
        self.assertFalse(mask[:-10].any())


class HardMaskSamplerTests(unittest.TestCase):
    def test_sampler_respects_the_planned_kind_probabilities(self) -> None:
        rng = np.random.default_rng(1)
        sampler = HardMaskSampler(_templates(size=256), DEFAULT_FINETUNE_PROBABILITIES)
        counts = {kind: 0 for kind in MASK_KINDS}

        for _ in range(2000):
            kind, _mask = sampler.sample(rng)
            counts[kind] += 1

        for kind, probability in DEFAULT_FINETUNE_PROBABILITIES.items():
            self.assertAlmostEqual(counts[kind] / 2000, probability, delta=0.03, msg=kind)

    def test_half_of_lake_samples_use_a_deep_lake(self) -> None:
        rng = np.random.default_rng(2)
        templates = _templates()
        sampler = HardMaskSampler(templates, {"lakes": 1.0})
        deep_count = 0
        total = 1000
        for _ in range(total):
            kind, mask = sampler.sample(rng)
            self.assertEqual(kind, "lakes")
            deep_count += bool(distance_transform_edt(mask).max() > 16.0)

        self.assertAlmostEqual(deep_count / total, 0.5, delta=0.08)

    def test_bad_probability_mapping_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HardMaskSampler(_templates(), {"lakes": 0.7})
        with self.assertRaises(ValueError):
            HardMaskSampler(_templates(), {"unknown": 1.0})


if __name__ == "__main__":
    unittest.main()
