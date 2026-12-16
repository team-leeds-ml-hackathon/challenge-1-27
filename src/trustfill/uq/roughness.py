"""Local-roughness uncertainty reference method."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from ..interface import ImageInfo
from ._common import _finalize_std, _observed_scale, _prepare_inputs


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    info: ImageInfo,
) -> np.ndarray:
    """Make uncertainty depend on visible texture and local reconstruction slope."""

    image, mask, mean = _prepare_inputs(masked_image, mask, mean)
    scale = _observed_scale(image, mask)
    gradient_y, gradient_x = np.gradient(mean)
    local_slope = gaussian_filter(np.hypot(gradient_x, gradient_y), sigma=2.0, mode="nearest")
    std = scale + 0.5 * local_slope
    return _finalize_std(std, mask)
