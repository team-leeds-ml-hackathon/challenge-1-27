"""Residual-learning UNet trained with synthetic AFM images (chosen on CRPS): mean and std from a trained network.

The model, its training and its prediction steps live in the repository's
``unet_implementations/`` folder (see its README.md); this file only connects
that folder's ``predict`` to the pipeline. In short, for each image:

1. scale it to 0-1 from its visible pixels,
2. pre-fill the gaps with a biharmonic fill,
3. the UNet gives mean = pre-fill + a learned correction, and a std,
4. scale both back to the image's units, with the std multiplied by one
   factor k fitted on validation scans (calibration.json).

The same as residual_learning_unet_crps but with 74 synthetic AFM images made by
Priyanga Gnanasekar in training (run daniel_E_fake_data; details in
unet_implementations/residual_learning_unet_synthetic_data.py).

It was trained with Gaussian CRPS / data range as the loss, and the saved
model is the epoch with the best validation CRPS. Its std is already
scaled, so the team calibration leaves it alone.

The trained model is in ``unet_implementations/models/residual_learning_unet_synthetic_data/``:
``model.pt`` (not in git) and ``calibration.json``. Without the weights,
``is_available`` returns False and the tests skip this method. torch is
needed (the ``ml`` extra).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from types import ModuleType

import numpy as np

from ..data import REPO_ROOT
from ..interface import ImageInfo, Prediction

FOLDER = REPO_ROOT / "unet_implementations"            # the self-contained UNet folder
MODEL_DIR = FOLDER / "models" / "residual_learning_unet_synthetic_data"   # model.pt + calibration.json


def is_available() -> bool:
    """True if the trained weights, their std scale and torch are all on this machine."""

    files_there = (MODEL_DIR / "model.pt").exists() and (MODEL_DIR / "calibration.json").exists()
    return files_there and importlib.util.find_spec("torch") is not None


def _runner() -> ModuleType:
    """The folder's residual_learning_unet_synthetic_data module, which loads MODEL_DIR.

    The folder is put on the Python path only here, so importing trustfill
    never needs it (or torch).
    """

    if str(FOLDER) not in sys.path:
        sys.path.insert(0, str(FOLDER))
    return importlib.import_module("residual_learning_unet_synthetic_data")


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return Prediction(mean, std) for one image, in its own units.

    The model is loaded on the first call and kept for the later ones.
    H and W must divide by 16 (the UNet halves the image 4 times).
    """

    mean, std = _runner().predict(masked_image, mask, info=info)
    return Prediction(mean=mean, std=std)
