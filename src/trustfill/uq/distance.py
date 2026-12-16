"""Distance-to-observation uncertainty reference method."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..interface import ImageInfo
from ._common import _finalize_std, _observed_scale, _prepare_inputs


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    info: ImageInfo,
) -> np.ndarray:
    """Make uncertainty grow with distance from the nearest observed pixel."""

    image, mask, mean = _prepare_inputs(masked_image, mask, mean)
    scale = _observed_scale(image, mask)
    distance = distance_transform_edt(mask)
    max_distance = float(distance.max()) if distance.size else 0.0
    if max_distance <= 0.0:
        return _finalize_std(np.zeros(image.shape, dtype=np.float64), mask)

    distance_ratio = distance / max_distance
    std = scale * (0.25 + 1.5 * distance_ratio)
    return _finalize_std(std, mask)
