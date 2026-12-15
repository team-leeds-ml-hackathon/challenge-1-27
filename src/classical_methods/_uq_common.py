"""Neutral input/output helpers shared by classical UQ methods.

These helpers validate the common method contract and enforce the stored
standard-deviation conventions. They deliberately contain no baseline error
model, no mask-kind priors, and no calibration parameters.
"""

from __future__ import annotations

import numpy as np


def _prepare_inputs(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and convert the common UQ inputs.

    Parameters use the same names as the public UQ method template:
    ``masked_image``, ``mask``, and optionally ``mean``.
    """

    image = np.asarray(masked_image, dtype=np.float64)
    missing_mask = np.asarray(mask, dtype=bool)
    if image.ndim != 2 or missing_mask.shape != image.shape:
        raise ValueError("image and mask must be two-dimensional arrays of the same shape")

    observed = ~missing_mask
    if not observed.any():
        raise ValueError("uncertainty estimation requires at least one observed pixel")
    if not np.isfinite(image[observed]).all():
        raise ValueError("observed image pixels contain non-finite values")

    if mean is not None:
        mean = np.asarray(mean, dtype=np.float64)
        if mean.shape != image.shape:
            raise ValueError("mean must have the same shape as image")
        if not np.isfinite(mean).all():
            raise ValueError("mean contains non-finite values")

    return image, missing_mask, mean


def _observed_scale(image: np.ndarray, mask: np.ndarray) -> float:
    """Return the population standard deviation of the observed pixels."""

    observed = np.asarray(image, dtype=np.float64)[~np.asarray(mask, dtype=bool)]
    if observed.size == 0:
        raise ValueError("uncertainty estimation requires at least one observed pixel")
    return float(np.std(observed, ddof=0, dtype=np.float64))


def _finalize_std(std: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Validate a standard deviation map and enforce the storage convention."""

    std = np.asarray(std, dtype=np.float64)
    missing_mask = np.asarray(mask, dtype=bool)
    if std.shape != missing_mask.shape:
        raise ValueError("std must have the same shape as mask")
    if not np.isfinite(std).all():
        raise ValueError("std contains non-finite values")
    std = np.maximum(std, 0.0)
    std = np.where(missing_mask, std, 0.0)
    return std.astype(np.float32)
