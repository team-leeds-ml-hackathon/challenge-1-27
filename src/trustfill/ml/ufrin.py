"""U-FRIN as a pre-trained ML method: mean and std from one model.

The model, training and prediction code live in ``experiments/ufrin/``. By
default this wrapper uses the ``cpu_seed0`` run:

    results/ufrin/cpu_seed0/best.pt
    results/ufrin/cpu_seed0/run_config.json
    results/ufrin/cpu_seed0/target_calibration.json

The weights are not in Git. Set ``UFRIN_RUN_DIR`` to use another run.

U-FRIN already applies its per-mask-kind std calibration, so the notebook's
team calibration is not applied to it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

from ..data import REPO_ROOT
from ..interface import ImageInfo, Prediction

FOLDER = REPO_ROOT / "experiments" / "ufrin"
RUN_DIR = Path(
    os.environ.get("UFRIN_RUN_DIR", REPO_ROOT / "results" / "ufrin" / "cpu_seed0")
)
_PREDICTOR = None


def is_available() -> bool:
    """True if the U-FRIN weights, config, calibration and torch are present."""
    required = (
        RUN_DIR / "best.pt",
        RUN_DIR / "run_config.json",
        RUN_DIR / "target_calibration.json",
    )
    return all(path.is_file() for path in required) and importlib.util.find_spec("torch") is not None


def _load_predictor():
    """Load U-FRIN once, using its saved per-mask-kind calibration."""
    global _PREDICTOR
    if _PREDICTOR is None:
        if not is_available():
            raise FileNotFoundError(
                "U-FRIN weights, config or calibration not found. Expected them in "
                f"{RUN_DIR}; run training or set UFRIN_RUN_DIR."
            )
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from experiments.ufrin.predict import load_predictor

        calibration = json.loads(
            (RUN_DIR / "target_calibration.json").read_text(encoding="utf-8")
        )["scale_per_kind"]
        _PREDICTOR = load_predictor(RUN_DIR, device="auto", calibration=calibration)
    return _PREDICTOR


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return Prediction(mean, std) for one image in its own units."""
    predictor = _load_predictor()
    prediction = predictor(masked_image, mask, info=info)
    return Prediction(mean=prediction.mean, std=prediction.std)
