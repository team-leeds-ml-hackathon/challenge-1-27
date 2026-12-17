"""Calibration: fit one std scale per mask kind for each method.

Why: most UQ methods get the *shape* of the uncertainty roughly right but not
its *size*. Calibration multiplies a method's std by one number per mask kind,
chosen so the std matches the errors the method really makes on
self-supervised samples (see samples.py). No hidden ground truth is used.

How: for each mask kind, over all compared pixels of that kind,

    scale = sqrt(mean(((truth - mean) / std) ** 2))

which is the Gaussian maximum-likelihood scale. A method whose std is half
its real errors gets a scale of 2.

The scales are saved in calibration_params.json and applied with
trustfill.pipeline.calibrated. Recalibrate after changing a method or the data:

    python -m trustfill.calibration.calibrate

This is an offline tool; the notebook only reads the JSON.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..interface import MASK_KINDS, Prediction, Sample
from ..pipeline import check_prediction
from .samples import MAX_UNION_MISSING_FRACTION, MIN_OBSERVED_PIXELS, MIN_RESIDUAL_PIXELS

CALIBRATION_PATH = Path(__file__).resolve().with_name("calibration_params.json")
DEFAULT_DATASETS = ["afm_height", "topography"]
DEFAULT_SEED = 0

# How the samples were made; stored in the JSON so results can be interpreted later.
PROTOCOL = {
    "samples": (
        "self-supervised: for each image and mask kind, an official mask of that kind from "
        "another image of the same dataset hides extra visible pixels; only those are compared"
    ),
    "orientations": "best of four flips; cutoff only left-right, and cutoff images skipped for cutoff",
    "minimum_residual_pixels": MIN_RESIDUAL_PIXELS,
    "maximum_union_missing_fraction": MAX_UNION_MISSING_FRACTION,
    "minimum_observed_pixels": MIN_OBSERVED_PIXELS,
    "fit": "Gaussian maximum likelihood: scale = sqrt(mean(((truth - mean) / std)^2)) per mask kind",
    "weighting": "every compared pixel of a mask kind counts equally",
    "uses_hidden_ground_truth": False,
}


def make_samples(datasets: list[str], seed: int) -> list[Sample]:
    """Make self-supervised samples for several datasets, in a fixed order."""

    from ..data import load_dataset
    from .samples import make_self_supervised_samples

    rng = np.random.default_rng(seed)
    all_samples: list[Sample] = []
    for dataset in datasets:
        data, manifest = load_dataset(dataset)
        samples, stats = make_self_supervised_samples(data, manifest, rng=rng, seed=seed)
        print(f"{dataset}: {stats['n_samples']} samples {stats['samples_per_kind']}")
        all_samples.extend(samples)
    return all_samples


def predict_samples(
    predictor: Callable[..., Prediction],
    samples: list[Sample],
    *,
    method_name: str,
) -> list[Prediction]:
    """Run a predictor on every sample and return the checked predictions."""

    predictions = []
    for sample in samples:
        prediction = predictor(sample.masked_image, sample.mask, info=sample.info)
        prediction = check_prediction(
            prediction,
            sample.masked_image,
            sample.mask,
            method_name=method_name,
            image_id=f"{sample.info.image_id} ({sample.info.mask_kind} sample)",
        )
        predictions.append(prediction)
    return predictions


def scales_from_predictions(
    samples: list[Sample],
    predictions: list[Prediction],
) -> tuple[dict[str, float], dict[str, int]]:
    """Fit one std scale per mask kind from predictions that were already made.

    Returns (scale_per_kind, n_pixels_per_kind).
    """

    sum_of_squares = {kind: 0.0 for kind in MASK_KINDS}
    n_pixels = {kind: 0 for kind in MASK_KINDS}
    for sample, (mean, std) in zip(samples, predictions):
        compared = sample.eval_mask
        z = (sample.truth[compared] - mean[compared]) / std[compared]
        sum_of_squares[sample.info.mask_kind] += float(np.sum(z**2))
        n_pixels[sample.info.mask_kind] += int(compared.sum())

    scale_per_kind = {}
    for kind in MASK_KINDS:
        if n_pixels[kind] == 0:
            raise ValueError(f"no calibration samples for mask kind {kind!r}")
        scale_per_kind[kind] = float(np.sqrt(sum_of_squares[kind] / n_pixels[kind]))
    return scale_per_kind, n_pixels


def fit_scale_per_kind(
    predictor: Callable[..., Prediction],
    samples: list[Sample],
    *,
    method_name: str,
) -> tuple[dict[str, float], dict[str, int]]:
    """Fit one std scale per mask kind. Returns (scale_per_kind, n_pixels_per_kind)."""

    predictions = predict_samples(predictor, samples, method_name=method_name)
    return scales_from_predictions(samples, predictions)


def load_calibration_file(path: Path | None = None) -> dict[str, Any]:
    """Load calibration_params.json."""

    path = path if path is not None else CALIBRATION_PATH
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run python -m trustfill.calibration.calibrate")
    return json.loads(path.read_text(encoding="utf-8"))


def load_scale_per_kind(method_name: str, path: Path | None = None) -> dict[str, float]:
    """Return the fitted scales for one method, e.g. "biharmonic+distance"."""

    calibrations = load_calibration_file(path).get("calibrations", {})
    if method_name not in calibrations:
        raise KeyError(
            f"No calibration for {method_name!r}. Calibrated: {sorted(calibrations)}. "
            "Run python -m trustfill.calibration.calibrate"
        )
    return {kind: float(scale) for kind, scale in calibrations[method_name]["scale_per_kind"].items()}


def main() -> None:
    from .. import JOINT_METHODS, RECONSTRUCTORS, UQ_METHODS
    from ..data import DATA_DIR
    from ..pipeline import pair

    parser = argparse.ArgumentParser(description="Fit one std scale per mask kind for each method.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, help="Datasets to calibrate on.")
    parser.add_argument(
        "--reconstructors",
        nargs="+",
        default=sorted(RECONSTRUCTORS),
        help="Reconstruction methods to pair with each UQ method.",
    )
    parser.add_argument("--uq", nargs="*", default=sorted(UQ_METHODS), help="UQ methods to calibrate.")
    parser.add_argument("--joint", nargs="*", default=sorted(JOINT_METHODS), help="Joint methods to calibrate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for the samples.")
    args = parser.parse_args()

    # Fail rather than silently calibrating on fewer datasets than asked for.
    for dataset in args.datasets:
        if not (DATA_DIR / f"{dataset}.npz").is_file():
            raise FileNotFoundError(
                f"{dataset} is not in {DATA_DIR}. Download it first: "
                f"python -c \"from trustfill.scoring import download_dataset; download_dataset('{dataset}')\""
            )

    # Every method to calibrate, as (name, predictor).
        # Every method to calibrate, as (name, predictor).
    methods = []
    for rec_name in args.reconstructors:
        for uq_name in args.uq:
            methods.append((f"{rec_name}+{uq_name}",
                            pair(RECONSTRUCTORS[rec_name], UQ_METHODS[uq_name])))
    for joint_name in args.joint:
        methods.append((joint_name, JOINT_METHODS[joint_name]))

    samples = make_samples(args.datasets, args.seed)
    n_samples_per_kind = {kind: sum(s.info.mask_kind == kind for s in samples) for kind in MASK_KINDS}

    params: dict[str, Any] = {"schema_version": 2, "protocol": PROTOCOL, "calibrations": {}}
    if CALIBRATION_PATH.is_file():
        existing = load_calibration_file()
        if existing.get("schema_version") == 2:
            params["calibrations"] = existing["calibrations"]  # keep other methods' entries

    for name, predictor in methods:
        scale_per_kind, n_pixels = fit_scale_per_kind(predictor, samples, method_name=name)
        params["calibrations"][name] = {
            "scale_per_kind": scale_per_kind,
            "n_pixels_per_kind": n_pixels,
            "n_samples_per_kind": n_samples_per_kind,
            "datasets": list(args.datasets),
            "seed": args.seed,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        scales = ", ".join(f"{kind} {scale:.3f}" for kind, scale in scale_per_kind.items())
        print(f"{name}: {scales}")

    CALIBRATION_PATH.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {CALIBRATION_PATH}")


if __name__ == "__main__":
    main()
