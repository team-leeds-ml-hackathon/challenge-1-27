"""Fit a global uncertainty scale from reconstruction residuals.

Each calibration sample is a mapping with:

- ``masked_image``: 2-D image with NaN at the task's original missing pixels.
- ``mask``: 2-D boolean missing mask used for reconstruction.
- ``mean``: 2-D reconstructed mean image.
- ``ground_truth``: 2-D image containing known values for residual evaluation.
- ``residual_mask`` (optional): boolean subset of ``mask`` on which ground truth
  is known. If omitted, all pixels of ``mask`` are used. Self-supervised union
  calibration uses this field to evaluate only the newly hidden visible pixels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def fit_global_scale(
    calibration_samples: Iterable[Mapping[str, Any]],
) -> float:
    """Fit alpha by Gaussian maximum likelihood for a global scale.

    The model is ``y - mean ~ N(0, (alpha * s_j)^2)``, where ``s_j`` is the
    population standard deviation of the observed pixels in calibration sample
    ``j``. The closed-form maximum-likelihood estimate is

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
    import argparse
    import json
    from collections import Counter
    from datetime import datetime, timezone
    from pathlib import Path

    from src.classical_methods import RECONSTRUCTORS
    from src.dataloader import DATA_DIR, DATASET_NAMES, load_dataset

    from .self_supervised import (
        MAX_UNION_MISSING_FRACTION,
        MIN_OBSERVED_PIXELS,
        MIN_RESIDUAL_PIXELS,
        build_self_supervised_samples,
    )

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
