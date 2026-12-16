"""Scale-normalized residual-calibrated global UQ baseline.

The baseline predicts one standard deviation per image:

    std = alpha * std(observed pixels)

where ``alpha`` is fitted from calibration residuals with a Gaussian likelihood.
The fitted scalar is loaded from ``calibration_params.json`` in this package.
This module intentionally contains no mask-kind factors and no heuristic noise
scale.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..interface import ImageInfo
from ._common import _finalize_std, _observed_scale, _prepare_inputs

# The fitted parameters live next to the calibration script that writes them.
CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "calibration" / "calibration_params.json"


def load_calibration_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load calibration metadata from disk."""

    calibration_path = Path(path) if path is not None else CALIBRATION_PATH
    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"Calibration file not found: {calibration_path}. "
            "Run python -m trustfill.calibration.calibrate_baseline."
        )
    with calibration_path.open(encoding="utf-8") as handle:
        params = json.load(handle)
    if not isinstance(params, dict):
        raise ValueError("Calibration file must contain a JSON object")
    return params


def load_calibrated_alpha(
    reconstruction_method: str,
    uq_method: str = "baseline",
    *,
    path: str | Path | None = None,
) -> float:
    """Return a fitted alpha for one reconstruction and UQ method pair."""

    params = load_calibration_params(path)
    calibrations = params.get("calibrations", {})
    try:
        entry = calibrations[reconstruction_method][uq_method]
        alpha = float(entry["alpha"])
    except (KeyError, TypeError, ValueError) as error:
        raise KeyError(
            f"No calibrated alpha for reconstructor '{reconstruction_method}' "
            f"and UQ method '{uq_method}'. Run the calibration script first."
        ) from error
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"Calibrated alpha must be finite and positive: {alpha!r}")
    return alpha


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
        ``estimate_std(masked_image, mask, mean, *, info) -> std``.
    """

    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    def estimate_std(
        masked_image: np.ndarray,
        mask: np.ndarray,
        mean: np.ndarray,
        *,
        info: ImageInfo,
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
