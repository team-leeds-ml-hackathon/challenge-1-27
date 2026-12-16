"""Local self-supervised score: check a method without the scoring server.

Uses the same self-supervised samples as calibration (extra visible pixels
hidden on purpose, see trustfill.calibration.samples), so no hidden ground
truth and no server output is involved.

The metrics follow the official ones (supplied_materials/Introduction.md):

- nrmse:        RMSE / data range                                  lower is better
- crps:         Gaussian CRPS / data range                         lower is better
- coverage_90:  share of pixels with |error| <= 1.645 * std        closest to 0.90
- calib_error:  mean |coverage - nominal| at 50, 80, 90 and 95 %   lower is better
- unc_err_corr: correlation of std with |error|                    higher is better

Like the server, each metric is computed per image, averaged per mask kind,
and the overall score is the mean over mask kinds. The data range is
max - min of the image's originally visible pixels (the server uses the full
true image, which we don't have). Values are converted to float32 first,
as the scoring client does.

Scoring a calibrated method on the images its scales were fitted on would
flatter it: with only a few official masks per kind (and identical cutoff
masks), the artificial holes largely repeat. So ``two_fold_calibrated_rows``
fits the scales on one half of the images and scores the other half, then
swaps. Trained methods need the same split: fitting, calibrating and scoring
on the same images would make them look better than they are.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .calibration.calibrate import scales_from_predictions
from .interface import MASK_KINDS, Prediction, Sample

NOMINAL_COVERAGES = (0.50, 0.80, 0.90, 0.95)
METRICS = ["nrmse", "crps", "coverage_90", "calib_error", "unc_err_corr"]


def gaussian_crps(error: np.ndarray, std: np.ndarray) -> np.ndarray:
    """CRPS of a Gaussian forecast for each pixel (closed form); error = truth - mean."""

    z = error / std
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return std * (z * (2 * ndtr(z) - 1) + 2 * density - 1 / np.sqrt(np.pi))


def score_one_sample(sample: Sample, mean: np.ndarray, std: np.ndarray) -> dict[str, float]:
    """All metrics for one sample, on its compared (artificially hidden) pixels."""

    truth = sample.truth
    compared = sample.eval_mask
    visible_truth = truth[np.isfinite(truth)]
    data_range = float(visible_truth.max() - visible_truth.min())

    true_values = truth[compared].astype(np.float32).astype(np.float64)
    predicted = mean[compared].astype(np.float32).astype(np.float64)
    stds = std[compared].astype(np.float32).astype(np.float64)
    error = true_values - predicted
    abs_error = np.abs(error)

    coverage_gaps = []
    for nominal in NOMINAL_COVERAGES:
        z = ndtri(0.5 + nominal / 2)  # two-sided Gaussian interval, e.g. 1.645 for 90 %
        coverage_gaps.append(abs(float(np.mean(abs_error <= z * stds)) - nominal))

    # A constant std (like the baseline's) has no correlation with the error;
    # the server reports 0 in that case, so we do too.
    if np.std(stds) == 0 or np.std(abs_error) == 0:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(stds, abs_error)[0, 1])

    return {
        "nrmse": float(np.sqrt(np.mean(error**2))) / data_range,
        "crps": float(np.mean(gaussian_crps(error, stds))) / data_range,
        "coverage_90": float(np.mean(abs_error <= 1.645 * stds)),
        "calib_error": float(np.mean(coverage_gaps)),
        "unc_err_corr": correlation,
    }


def score_rows(
    samples: list[Sample],
    predictions: list[Prediction],
    scale_per_kind: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """One row of metrics per sample. If scale_per_kind is given, std is scaled first."""

    rows: list[dict[str, object]] = []
    for sample, (mean, std) in zip(samples, predictions):
        if scale_per_kind is not None:
            std = std * scale_per_kind[sample.info.mask_kind]
        row: dict[str, object] = {"image_id": sample.info.image_id, "mask_kind": sample.info.mask_kind}
        row.update(score_one_sample(sample, mean, std))
        rows.append(row)
    return rows


def image_fold(image_id: str) -> int:
    """Put each image in fold 0 or 1, fixed by its ID (CRC32 checksum, stable between runs)."""

    return zlib.crc32(image_id.encode("utf-8")) % 2


def two_fold_calibrated_rows(samples: list[Sample], predictions: list[Prediction]) -> list[dict[str, object]]:
    """Score calibrated predictions honestly: scales always come from the other half of the images."""

    rows: list[dict[str, object]] = []
    for scored_fold in (0, 1):
        fit_samples, fit_predictions = [], []
        test_samples, test_predictions = [], []
        for sample, prediction in zip(samples, predictions):
            if image_fold(sample.info.image_id) == scored_fold:
                test_samples.append(sample)
                test_predictions.append(prediction)
            else:
                fit_samples.append(sample)
                fit_predictions.append(prediction)
        scale_per_kind, _ = scales_from_predictions(fit_samples, fit_predictions)
        rows.extend(score_rows(test_samples, test_predictions, scale_per_kind))
    return rows


def summarise(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Average the per-sample rows per mask kind, plus an overall row (mean over kinds)."""

    table = pd.DataFrame(rows)
    per_kind = table.groupby("mask_kind")[METRICS].mean()
    per_kind["n_samples"] = table.groupby("mask_kind").size()
    per_kind = per_kind.reindex([kind for kind in MASK_KINDS if kind in per_kind.index])
    overall = per_kind[METRICS].mean().to_frame("overall").T
    overall["n_samples"] = int(per_kind["n_samples"].sum())
    summary = pd.concat([per_kind, overall])
    summary.index.name = "mask_kind"
    return summary[["n_samples", *METRICS]]
