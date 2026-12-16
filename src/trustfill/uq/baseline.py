"""Global baseline UQ: the same std at every missing pixel of an image.

    std = std(observed pixels)

On its own this is only a rough size for the errors. Calibration then
multiplies it by one scale per mask kind (see trustfill.calibration), which
turns it into the calibrated baseline that the other methods must beat.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo
from ._common import _finalize_std, _observed_scale, _prepare_inputs


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    info: ImageInfo,
) -> np.ndarray:
    """Return the standard deviation of the observed pixels at every missing pixel."""

    image, missing_mask, _mean = _prepare_inputs(masked_image, mask, mean)
    std = np.zeros(image.shape, dtype=np.float64)
    std[missing_mask] = _observed_scale(image, missing_mask)
    return _finalize_std(std, missing_mask)
