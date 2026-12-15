"""Self-supervised calibration masks for the residual-calibrated baseline.

The challenge provides masked images only. To obtain known calibration
residuals without using hidden ground truth, this module adds an artificial
missing mask that lies entirely inside the originally visible pixels:

1. Reuse official masks from the same dataset as shape templates, grouped by
   official mask kind.
2. For each target image and each artificial mask kind, select one template and
   choose the horizontal/vertical flip with the most usable artificial pixels.
3. Intersect that template with the target image's originally visible pixels.
4. Reconstruct with the union of the original mask and the artificial mask.
5. Evaluate residuals only at the artificial pixels, whose true values are
   known. Original missing pixels are never used as calibration truth.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

MIN_RESIDUAL_PIXELS = 128
MAX_UNION_MISSING_FRACTION = 0.80
MIN_OBSERVED_PIXELS = 4096


def _flip_candidates(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    return (
        mask,
        np.fliplr(mask),
        np.flipud(mask),
        np.flipud(np.fliplr(mask)),
    )


def build_self_supervised_samples(
    data: Mapping[str, Mapping[str, np.ndarray]],
    manifest: Mapping[str, Mapping[str, Any]],
    reconstructor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create calibration samples from originally visible pixels of one dataset.

    ``data`` and ``manifest`` are the mappings returned by the dataloader for one
    dataset. The reconstructor receives the original masked image and the union
    of the original and artificial masks. The caller remains responsible for
    combining samples across datasets and for fitting the scale.
    """

    templates_by_kind: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for image_id, sample in data.items():
        kind = str(manifest[image_id]["mask_kind"])
        templates_by_kind[kind].append((image_id, np.asarray(sample["mask"], dtype=bool)))

    mask_kinds = sorted(templates_by_kind)
    samples: list[dict[str, Any]] = []
    skipped = Counter()
    artificial_counts = Counter()
    union_missing_fractions: list[float] = []

    for target_id in sorted(data):
        target_sample = data[target_id]
        target_mask = np.asarray(target_sample["mask"], dtype=bool)
        target_kind = str(manifest[target_id]["mask_kind"])
        visible = ~target_mask

        for artificial_kind in mask_kinds:
            candidates = [
                (source_id, template)
                for source_id, template in templates_by_kind[artificial_kind]
                if source_id != target_id
            ]
            if not candidates:
                skipped["no_template"] += 1
                continue

            _source_id, template = candidates[int(rng.integers(len(candidates)))]
            best_mask = None
            best_count = 0
            best_union = None

            for transformed in _flip_candidates(template):
                artificial_mask = transformed & visible
                residual_count = int(artificial_mask.sum())
                if residual_count < MIN_RESIDUAL_PIXELS:
                    continue
                union_mask = target_mask | artificial_mask
                union_missing = float(union_mask.mean())
                if union_missing > MAX_UNION_MISSING_FRACTION:
                    continue
                if int((~union_mask).sum()) < MIN_OBSERVED_PIXELS:
                    continue
                if residual_count > best_count:
                    best_count = residual_count
                    best_mask = artificial_mask
                    best_union = union_mask

            if best_mask is None:
                skipped["thresholds"] += 1
                continue

            image = np.asarray(target_sample["masked"], dtype=np.float64)
            observed = image[~best_union]
            if not np.isfinite(observed).all():
                raise ValueError(f"{target_id}: non-finite observed pixels")
            observed_scale = float(np.std(observed, ddof=0, dtype=np.float64))
            if not np.isfinite(observed_scale) or observed_scale <= 0:
                skipped["degenerate_scale"] += 1
                continue

            mean = np.asarray(reconstructor(target_sample["masked"], best_union), dtype=np.float64)
            if mean.shape != image.shape or not np.isfinite(mean).all():
                raise ValueError(f"{target_id}: reconstructor returned an invalid mean image")

            samples.append(
                {
                    "image_id": target_id,
                    "original_mask_kind": target_kind,
                    "artificial_mask_kind": artificial_kind,
                    "masked_image": target_sample["masked"],
                    "mask": best_union,
                    "mean": mean,
                    "ground_truth": target_sample["masked"],
                    "residual_mask": best_mask,
                }
            )
            artificial_counts[artificial_kind] += 1
            union_missing_fractions.append(float(best_union.mean()))

    stats = {
        "n_targets": len(data),
        "n_samples": len(samples),
        "n_pixels": int(sum(int(sample["residual_mask"].sum()) for sample in samples)),
        "n_skipped": int(sum(skipped.values())),
        "skipped": dict(sorted(skipped.items())),
        "artificial_mask_type_counts": dict(sorted(artificial_counts.items())),
        "union_missing_fraction_mean": (
            float(np.mean(union_missing_fractions)) if union_missing_fractions else None
        ),
    }
    return samples, stats
