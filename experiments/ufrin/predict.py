"""Load a trained U-FRIN checkpoint and expose the trustfill Prediction API."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trustfill.interface import MASK_KINDS, ImageInfo, Prediction

from .data import MASK_INDEX, robust_normalise
from .model import UFRIN, UFRINConfig


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine")
    return resolved


class UFRINPredictor:
    """A callable ``predictor(masked_image, mask, *, info) -> Prediction``.

    The model returns normalised coordinates. This wrapper normalises from the
    observed pixels, converts the Gaussian mean/std back to the input units,
    restores the observation, and optionally applies one std scale per mask
    kind.
    """

    def __init__(
        self,
        model: UFRIN,
        model_config: UFRINConfig,
        *,
        device: str | torch.device | None = "auto",
        calibration: Mapping[str, float] | None = None,
    ) -> None:
        self.model = model
        self.model_config = model_config
        self.device = _resolve_device(device)
        self.model.to(self.device)
        self.model.eval()
        self.calibration = self._validate_calibration(calibration)

    @staticmethod
    def _validate_calibration(
        calibration: Mapping[str, float] | None,
    ) -> dict[str, float] | None:
        if calibration is None:
            return None
        missing = [kind for kind in MASK_KINDS if kind not in calibration]
        if missing:
            raise ValueError(f"calibration is missing mask kind(s): {missing}")
        checked: dict[str, float] = {}
        for kind in MASK_KINDS:
            value = float(calibration[kind])
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"calibration scale for {kind!r} must be finite and > 0, got {value}")
            checked[kind] = value
        return checked

    def predict(
        self,
        masked_image: np.ndarray,
        mask: np.ndarray,
        *,
        info: ImageInfo,
    ) -> Prediction:
        image = np.asarray(masked_image, dtype=np.float64)
        missing = np.asarray(mask, dtype=bool)
        if image.ndim != 2 or image.shape != missing.shape:
            raise ValueError(
                f"expected a 2-D image and mask of the same shape, got {image.shape} and {missing.shape}"
            )
        observed = ~missing
        if not np.isfinite(image[observed]).all():
            raise ValueError("observed pixels must be finite")

        normalised, centre, scale = robust_normalise(image, missing)
        input_image = np.where(missing, 0.0, normalised).astype(np.float32)
        kind_index = MASK_INDEX.get(info.mask_kind, -1)

        image_tensor = torch.from_numpy(input_image).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(missing).unsqueeze(0).to(self.device)
        kind_tensor = torch.tensor([kind_index], dtype=torch.long, device=self.device)
        with torch.no_grad():
            mean_normalised, logvar = self.model(image_tensor, mask_tensor, kind=kind_tensor)
        mean = mean_normalised.cpu().numpy()[0].astype(np.float64) * scale + centre
        std = np.exp(0.5 * logvar.cpu().numpy()[0].astype(np.float64)) * scale
        if self.calibration is not None:
            std = std * self.calibration[info.mask_kind]

        mean[observed] = image[observed]
        std[observed] = 0.0
        if not np.isfinite(mean[missing]).all() or not np.isfinite(std[missing]).all():
            raise FloatingPointError(f"{info.image_id}: U-FRIN produced a non-finite prediction")
        if (std[missing] <= 0.0).any():
            raise FloatingPointError(f"{info.image_id}: U-FRIN produced a non-positive std")
        return Prediction(mean=mean, std=std)

    def __call__(
        self,
        masked_image: np.ndarray,
        mask: np.ndarray,
        *,
        info: ImageInfo,
    ) -> Prediction:
        return self.predict(masked_image, mask, info=info)


def load_predictor(
    run_dir: str | Path,
    *,
    device: str | torch.device | None = "auto",
    calibration: Mapping[str, float] | None = None,
    checkpoint_name: str = "best.pt",
) -> UFRINPredictor:
    """Load ``run_config.json`` and a checkpoint from a training run."""

    root = Path(run_dir)
    config_path = root / "run_config.json"
    checkpoint_path = root / checkpoint_name
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run config: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    payload: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    if "model_config" not in payload:
        raise ValueError(f"{config_path}: missing 'model_config'")
    model_config = UFRINConfig.from_dict(dict(payload["model_config"]))
    resolved_device = _resolve_device(device)
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model = UFRIN(model_config)
    model.load_state_dict(state)
    return UFRINPredictor(
        model,
        model_config,
        device=resolved_device,
        calibration=calibration,
    )
