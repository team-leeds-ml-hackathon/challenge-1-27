"""Offline self-supervised calibration for the residual-calibrated baseline.

This file is an offline experiment tool. The runtime notebook does not perform
calibration; it only loads the fitted scalar from ``calibration_params.json``.

The protocol uses currently visible pixels of the downloaded challenge images:

1. Reuse official masks from the same dataset as shape templates, grouped by
   official mask kind.
2. For each target image and each artificial mask kind, select one template and
   choose the horizontal/vertical flip with the most usable artificial pixels.
3. Intersect that template with the target image's originally visible pixels.
4. Reconstruct with the union of the original mask and the artificial mask.
5. Evaluate residuals only at the artificial pixels, whose true values are
   already visible. Original missing pixels never provide calibration truth.
6. Fit one dimensionless alpha by Gaussian maximum likelihood.

Run from the repository root with:

    python -m trustfill.calibration.calibrate_baseline
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..interface import ImageInfo, image_seed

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
    reconstructor: Callable[..., np.ndarray],
    *,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create calibration samples from originally visible pixels of one dataset.

    ``data`` and ``manifest`` are the mappings returned by ``trustfill.data.load_dataset`` for one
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

            info = ImageInfo(
                dataset=str(manifest[target_id]["dataset"]),
                image_id=target_id,
                mask_kind=artificial_kind,
                missing_fraction=float(best_union.mean()),
                seed=image_seed(0, f"{target_id}+{artificial_kind}"),
            )
            mean = reconstructor(target_sample["masked"], best_union, info=info)
            mean = np.asarray(mean, dtype=np.float64)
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


def fit_global_scale(
    calibration_samples: Iterable[Mapping[str, Any]],
) -> float:
    """Fit alpha by Gaussian maximum likelihood for a global scale.

    Each calibration sample contains ``masked_image``, ``mask``, ``mean``,
    ``ground_truth``, and optionally ``residual_mask``. The model is
    ``y - mean ~ N(0, (alpha * s_j)^2)``, where ``s_j`` is the population
    standard deviation of the observed pixels in sample ``j``. The closed-form
    maximum-likelihood estimate is

    ``alpha = sqrt(mean(((y - mean) / s_j) ** 2))``

    over all evaluated calibration pixels.
    """

    squared_error_sum = 0.0
    pixel_count = 0

    for index, sample in enumerate(calibration_samples):
        try:
            image = np.asarray(sample["masked_image"], dtype=np.float64)
            mask = np.asarray(sample["mask"], dtype=bool)
            mean = np.asarray(sample["mean"], dtype=np.float64)
            truth = np.asarray(sample["ground_truth"], dtype=np.float64)
        except KeyError as error:
            raise KeyError(f"calibration sample {index} is missing {error}") from error

        residual_mask = np.asarray(sample.get("residual_mask", mask), dtype=bool)
        if image.ndim != 2 or mask.shape != image.shape or mean.shape != image.shape:
            raise ValueError(f"calibration sample {index}: invalid array shape")
        if truth.shape != image.shape or residual_mask.shape != image.shape:
            raise ValueError(f"calibration sample {index}: invalid array shape")
        if np.any(residual_mask & ~mask):
            raise ValueError(
                f"calibration sample {index}: residual_mask must be a subset of mask"
            )

        observed = ~mask
        if not observed.any():
            raise ValueError(f"calibration sample {index}: no observed pixels")
        if not np.isfinite(image[observed]).all():
            raise ValueError(f"calibration sample {index}: non-finite observed pixels")
        if not np.isfinite(mean).all():
            raise ValueError(f"calibration sample {index}: non-finite mean")
        if not np.isfinite(truth[residual_mask]).all():
            raise ValueError(f"calibration sample {index}: non-finite ground truth")
        if not residual_mask.any():
            continue

        observed_scale = float(np.std(image[observed], ddof=0, dtype=np.float64))
        if not np.isfinite(observed_scale) or observed_scale <= 0:
            raise ValueError(
                f"calibration sample {index}: observed scale is not finite and positive"
            )

        residual = truth[residual_mask] - mean[residual_mask]
        normalized = residual / observed_scale
        squared_error_sum += float(np.sum(normalized**2))
        pixel_count += residual.size

    if pixel_count == 0:
        raise ValueError("No valid calibration pixels were found")
    if not np.isfinite(squared_error_sum):
        raise ValueError("Calibration residuals produced a non-finite value")

    alpha = float(np.sqrt(squared_error_sum / pixel_count))
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Calibration produced an invalid alpha")
    return alpha


def _main() -> None:
    from trustfill import RECONSTRUCTORS
    from trustfill.data import DATA_DIR, DATASET_NAMES, load_dataset

    parser = argparse.ArgumentParser(
        description="Fit residual-calibrated baseline alpha from self-supervised masks."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to use. Default: all locally available challenge datasets.",
    )
    parser.add_argument(
        "--reconstructors",
        nargs="+",
        default=["biharmonic"],
        help="Registered reconstruction method IDs to calibrate.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for mask selection.")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name("calibration_params.json")),
        help="Output JSON file.",
    )
    args = parser.parse_args()

    available = [
        name
        for name in DATASET_NAMES
        if (DATA_DIR / f"{name}.npz").is_file()
        and (DATA_DIR / f"{name}_manifest.json").is_file()
    ]
    datasets = args.datasets or available
    if not datasets:
        raise RuntimeError("No local challenge datasets are available")
    unknown_datasets = [name for name in datasets if name not in DATASET_NAMES]
    if unknown_datasets:
        raise ValueError(f"Unknown dataset name(s): {unknown_datasets}")
    unknown_reconstructors = [
        name for name in args.reconstructors if name not in RECONSTRUCTORS
    ]
    if unknown_reconstructors:
        raise ValueError(f"Unknown reconstruction method(s): {unknown_reconstructors}")

    loaded = {name: load_dataset(name, DATA_DIR) for name in datasets}
    output_path = Path(args.output)
    existing = {}
    if output_path.is_file():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            existing = {}
    calibrations = existing.setdefault("calibrations", {})

    for reconstructor_id in args.reconstructors:
        reconstructor = RECONSTRUCTORS[reconstructor_id]
        # Reset the RNG per reconstructor so that every method is calibrated on
        # the same artificial-mask realization.
        rng = np.random.default_rng(args.seed)
        all_samples = []
        dataset_stats = {}
        for dataset_name in datasets:
            data, manifest = loaded[dataset_name]
            samples, stats = build_self_supervised_samples(
                data,
                manifest,
                reconstructor,
                rng=rng,
            )
            all_samples.extend(samples)
            dataset_stats[dataset_name] = stats

        alpha = fit_global_scale(all_samples)
        n_pixels = int(sum(int(sample["residual_mask"].sum()) for sample in all_samples))
        artificial_counts = Counter(
            sample["artificial_mask_kind"] for sample in all_samples
        )
        union_fractions = [float(sample["mask"].mean()) for sample in all_samples]
        calibrations.setdefault(reconstructor_id, {})["baseline"] = {
            "alpha": alpha,
            "n_samples": len(all_samples),
            "n_pixels": n_pixels,
            "dataset_stats": dataset_stats,
            "artificial_mask_type_counts": dict(sorted(artificial_counts.items())),
            "union_missing_fraction_mean": (
                float(np.mean(union_fractions)) if union_fractions else None
            ),
            "protocol": {
                "name": "self_supervised_union_official_mask_calibration",
                "datasets": list(datasets),
                "seed": args.seed,
                "mask_sources": "official masks grouped by mask kind from the same dataset",
                "artificial_mask_selection": (
                    "one random official template per target image and mask kind; "
                    "best of four horizontal/vertical flips"
                ),
                "minimum_residual_pixels": MIN_RESIDUAL_PIXELS,
                "maximum_union_missing_fraction": MAX_UNION_MISSING_FRACTION,
                "minimum_observed_pixels": MIN_OBSERVED_PIXELS,
                "observed_scale": "population standard deviation of observed pixels after union mask",
                "loss": "Gaussian NLL, closed-form global alpha",
                "residual_mask": "artificial missing pixels that were originally visible",
                "uses_hidden_ground_truth": False,
                "weighting": "pixel",
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        print(
            f"{reconstructor_id}: alpha={alpha:.6f}, samples={len(all_samples)}, "
            f"pixels={n_pixels}"
        )

    existing["schema_version"] = 1
    output_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    _main()
