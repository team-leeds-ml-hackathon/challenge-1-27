"""Run methods on a whole dataset and enforce the output rules in one place.

A "predictor" is any function with this shape:

    predictor(masked_image, mask, *, info) -> Prediction(mean, std)

Joint methods already have it. For the other kinds:

- reconstruction + UQ method:  predictor = pair(reconstruct, estimate_std)
- trained method:               model = MyMethod(); model.fit(samples)
                                predictor = model.predict

``run_method`` then runs a predictor on every image and checks the result, so
individual methods don't have to.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .interface import ImageInfo, Prediction


def pair(
    reconstruct: Callable[..., np.ndarray],
    estimate_std: Callable[..., np.ndarray],
) -> Callable[..., Prediction]:
    """Combine a reconstruction method and a UQ method into one predictor."""

    def predictor(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
        mean = reconstruct(masked_image, mask, info=info)
        # Put the observed pixels back before the UQ method sees the mean.
        # Some UQ methods use the whole mean image (e.g. its slope), so it
        # must hold the real values wherever they are known.
        mean = keep_observed_pixels(mean, masked_image, mask)
        std = estimate_std(masked_image, mask, mean, info=info)
        return Prediction(mean=mean, std=std)

    return predictor


def keep_observed_pixels(mean: np.ndarray, masked_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of mean with the observed pixels set to their known values."""

    mean = np.array(mean, dtype=np.float64)  # a copy, so the method's array is untouched
    observed = ~mask
    mean[observed] = masked_image[observed]
    return mean


def check_prediction(
    prediction: Prediction,
    masked_image: np.ndarray,
    mask: np.ndarray,
    *,
    method_name: str,
    image_id: str,
) -> Prediction:
    """Check one prediction against the output rules and return a cleaned copy.

    Fixed silently (harmless conventions):
      - observed pixels in mean are set to their known values;
      - std is set to 0 at observed pixels.
    Raised as errors (real problems in the method):
      - mean or std has the wrong shape;
      - mean or std is NaN or infinite at a missing pixel;
      - std is not greater than 0 at a missing pixel.
    """

    where = f"{method_name} on {image_id}"
    mean, std = prediction  # works for Prediction and for a plain (mean, std) tuple
    mean = np.asarray(mean)
    std = np.asarray(std)

    if mean.shape != mask.shape:
        raise ValueError(f"{where}: mean has shape {mean.shape}, expected {mask.shape}")
    if std.shape != mask.shape:
        raise ValueError(f"{where}: std has shape {std.shape}, expected {mask.shape}")

    bad_mean = int((~np.isfinite(mean[mask])).sum())
    if bad_mean:
        raise ValueError(f"{where}: mean is NaN or infinite at {bad_mean} missing pixels")
    bad_std = int((~np.isfinite(std[mask])).sum())
    if bad_std:
        raise ValueError(f"{where}: std is NaN or infinite at {bad_std} missing pixels")

    # The scoring client sends std as float32, so a tiny positive float64
    # value could become 0 on the way. Check the value that will be sent.
    not_positive = int((std[mask].astype(np.float32) <= 0).sum())
    if not_positive:
        raise ValueError(f"{where}: std must be greater than 0 at every missing pixel ({not_positive} are not)")

    clean_mean = keep_observed_pixels(mean, masked_image, mask)
    clean_std = np.where(mask, std, 0.0)
    return Prediction(mean=clean_mean, std=clean_std)


def run_method(
    predictor: Callable[..., Prediction],
    data: dict[str, dict[str, np.ndarray]],
    infos: dict[str, ImageInfo],
    *,
    method_name: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Run a predictor on every image and return checked predictions.

    data:  {image_id: {"masked": ..., "mask": ...}} from trustfill.data.load_dataset
    infos: {image_id: ImageInfo} from trustfill.interface.make_infos

    Returns {image_id: {"mean": ..., "std": ...}}, the format the scoring
    client expects.
    """

    predictions = {}
    for image_id, sample in data.items():
        masked_image = sample["masked"]
        mask = np.asarray(sample["mask"], dtype=bool)
        prediction = predictor(masked_image, mask, info=infos[image_id])
        prediction = check_prediction(
            prediction, masked_image, mask, method_name=method_name, image_id=image_id
        )
        predictions[image_id] = {"mean": prediction.mean, "std": prediction.std}
    return predictions
