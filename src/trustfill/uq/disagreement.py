"""Disagreement-between-fills uncertainty reference method."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ..interface import ImageInfo
from ._common import _finalize_std, _observed_scale, _prepare_inputs


def _nearest_fill(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    indices = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return np.asarray(image[tuple(indices)], dtype=np.float64)


def _normalized_fill(
    image: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    fallback: np.ndarray,
) -> np.ndarray:
    weights = (~mask).astype(np.float64)
    values = np.where(mask, 0.0, image)
    numerator = gaussian_filter(values, sigma=sigma, mode="nearest")
    denominator = gaussian_filter(weights, sigma=sigma, mode="nearest")
    filled = np.divide(
        numerator,
        denominator,
        out=fallback.copy(),
        where=denominator > 1e-8,
    )
    return np.where(mask, filled, image)


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    info: ImageInfo,
) -> np.ndarray:
    """Estimate uncertainty from disagreement among several deterministic fills."""

    image, mask, mean = _prepare_inputs(masked_image, mask, mean)
    scale = _observed_scale(image, mask)
    nearest = _nearest_fill(image, mask)
    candidates = [
        np.asarray(mean, dtype=np.float64),
        nearest,
        _normalized_fill(image, mask, sigma=1.5, fallback=nearest),
        _normalized_fill(image, mask, sigma=4.0, fallback=nearest),
    ]
    disagreement = np.std(np.stack(candidates, axis=0), axis=0)
    std = disagreement + 0.05 * scale
    return _finalize_std(std, mask)
