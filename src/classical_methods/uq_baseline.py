"""Scale-normalized residual-calibrated global UQ baseline.

The baseline predicts one standard deviation per image:

    std = alpha * std(observed pixels)

where ``alpha`` is fitted from calibration residuals with a Gaussian likelihood.
It intentionally contains no mask-kind factors and no heuristic noise scale.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._uq_common import _finalize_std, _observed_scale, _prepare_inputs


def make_calibrated_baseline(alpha: float) -> Callable[..., np.ndarray]:
    """Create a calibrated global baseline UQ estimator.

    Parameters
    ----------
    alpha:
        Fitted dimensionless ratio between the reconstruction-error scale and
        the observed-image standard deviation. It must be finite and positive.

    Returns
    -------
    estimate_std:
        A UQ callable with the standard signature
        ``estimate_std(masked_image, mask, mean, *, mask_kind) -> std``.
    """

    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    def estimate_std(
        masked_image: np.ndarray,
        mask: np.ndarray,
        mean: np.ndarray,
        *,
        mask_kind: str,
    ) -> np.ndarray:
        """Return a constant global standard deviation at every missing pixel."""

        image, missing_mask, _mean = _prepare_inputs(masked_image, mask, mean)
        std = np.zeros(image.shape, dtype=np.float64)
        if not missing_mask.any():
            return _finalize_std(std, missing_mask)

        observed_scale = _observed_scale(image, missing_mask)
        if not np.isfinite(observed_scale) or observed_scale <= 0:
            raise ValueError(
                "observed image scale is zero; no calibrated absolute fallback is configured"
            )

        sigma = alpha * observed_scale
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("calibrated uncertainty scale must be finite and positive")

        std[missing_mask] = sigma
        return _finalize_std(std, missing_mask)

    return estimate_std
