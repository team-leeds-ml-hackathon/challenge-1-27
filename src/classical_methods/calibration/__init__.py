"""Load fitted UQ calibration parameters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CALIBRATION_PATH = Path(__file__).with_name("calibration_params.json")


def load_calibration_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load calibration metadata from disk."""

    calibration_path = Path(path) if path is not None else CALIBRATION_PATH
    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"Calibration file not found: {calibration_path}. "
            "Run python -m src.classical_methods.calibration.fit_uq_scale."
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
