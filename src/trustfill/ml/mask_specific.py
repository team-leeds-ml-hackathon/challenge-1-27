"""Mask-specific method: a different model for each mask kind.

Each mask kind is filled by the model that predicted the most reliable
uncertainty for it on the official server: the lowest mean normalised error
over the four uncertainty metrics (crps, calib_error, coverage_90,
unc_err_corr), in the saved comparison run of notebook 03
(notebooks/comparison_results/topography_2026-12-17). Change ``CHOICE`` to
use other models.

    scan_lines      gp (team-calibrated)
    random_lines    residual_learning_unet_150ep_avg
    lakes           residual_learning_unet_extra_data_avg
    blobs           residual_learning_unet_extra_data
    dropped_pixels  gp (team-calibrated)
    cutoff          residual_learning_unet_150ep

The U-Nets apply their own std scaling. The GP is normally calibrated by the
pipeline, but ML methods are left alone, so its team scales per mask kind
(calibration_params.json) are applied here. As an ML method it runs from
notebook 01 with SELECTED_ML_METHODS = ["mask_specific"].

Needs the weights of every U-Net it uses (python -m trustfill.ml.download);
without them ``is_available`` returns False and the tests skip it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

import numpy as np

from ..calibration.calibrate import load_scale_per_kind
from ..interface import MASK_KINDS, ImageInfo, Prediction
from ..joint.gp import predict as gp_predict
from ..pipeline import by_mask_kind, calibrated

# The model used for each mask kind: "gp" or the name of a U-Net in ml/.
CHOICE = {
    "scan_lines": "gp",
    "random_lines": "residual_learning_unet_150ep_avg",
    "lakes": "residual_learning_unet_extra_data_avg",
    "blobs": "residual_learning_unet_extra_data",
    "dropped_pixels": "gp",
    "cutoff": "residual_learning_unet_150ep",
}

_PREDICTOR: Callable[..., Prediction] | None = None


def _unet_module(name: str) -> ModuleType:
    """The ml/ wrapper of one U-Net, e.g. ml/residual_learning_unet_150ep.py."""

    return importlib.import_module(f"{__package__}.{name}")


def is_available() -> bool:
    """True if every U-Net in CHOICE has its weights (and torch) on this machine."""

    return all(_unet_module(name).is_available() for name in set(CHOICE.values()) if name != "gp")


def _build_predictor() -> Callable[..., Prediction]:
    """One predictor that hands each image to the model chosen for its mask kind."""

    missing = [kind for kind in MASK_KINDS if kind not in CHOICE]
    if missing:
        raise ValueError(f"CHOICE has no model for mask kind(s) {missing}")
    gp = calibrated(gp_predict, load_scale_per_kind("gp"))
    methods = {kind: gp if name == "gp" else _unet_module(name).predict for kind, name in CHOICE.items()}
    return by_mask_kind(methods, default=methods["cutoff"])


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return Prediction(mean, std) from the model chosen for this image's mask kind."""

    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = _build_predictor()
    mean, std = _PREDICTOR(masked_image, mask, info=info)
    return Prediction(mean=mean, std=std)
