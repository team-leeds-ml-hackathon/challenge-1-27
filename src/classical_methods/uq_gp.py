"""Gaussian-process predictive uncertainty.

Returns the predictive standard deviation of the Gaussian process in ``gp.py``:

    var(x*) = k(0) - k*^T (K + sigma_n^2 I)^-1 k*

It is small next to observed pixels (close to the measurement noise sigma_n)
and grows towards sqrt(sigma_f^2 + sigma_n^2) far from any observation. The
std comes straight from the model and is not rescaled or calibrated, so it is
independent of the baseline and its calibration.

Reconstructor constraint: this std describes the error of the GP mean
(``RECONSTRUCTORS["gp"]``). With another reconstructor it is still the GP's
uncertainty, not that reconstructor's, so pair it with ``gp``. The GP is
solved once per image and the result is shared with ``gp.reconstruct``.
"""

from __future__ import annotations

import numpy as np

from ._uq_common import _finalize_std, _prepare_inputs
from .gp import _gp_predict


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    mask_kind: str,
) -> np.ndarray:
    """Gaussian-process predictive standard deviation at the missing pixels.

    ``mean`` and ``mask_kind`` are accepted for the common interface; the GP
    std is computed from ``masked_image`` and ``mask`` alone.
    """

    image, mask, mean = _prepare_inputs(masked_image, mask, mean)
    _, std, _ = _gp_predict(image, mask)
    return _finalize_std(std, mask)
