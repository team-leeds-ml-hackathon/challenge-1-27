"""The small data types shared by every method.

- ImageInfo: facts about one image (dataset, ID, mask kind, ...), passed to
  every method as the keyword argument ``info``.
- Prediction: what a joint method returns, a (mean, std) pair.
- Sample: one training or calibration example for methods that learn.

See src/trustfill/README.md for how methods use them.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

# The six official mask types.
MASK_KINDS = ("scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff")


@dataclass(frozen=True)
class ImageInfo:
    """Facts about one image that a method may use. Methods are free to ignore it."""

    dataset: str  # e.g. "topography"
    image_id: str
    mask_kind: str  # one of MASK_KINDS
    missing_fraction: float  # share of pixels that are missing, 0 to 1
    seed: int  # use this for any randomness: np.random.default_rng(info.seed)


class Prediction(NamedTuple):
    """Mean and standard deviation images returned by a joint method.

    It unpacks like a tuple: ``mean, std = predict(...)``.
    """

    mean: np.ndarray
    std: np.ndarray


@dataclass
class Sample:
    """One example for a method that learns from data (see template_trained.py).

    ``truth`` holds the true values and ``eval_mask`` marks the pixels where the
    truth is known and should be compared. Both are None when there is nothing
    to compare against (e.g. a challenge image as it was downloaded).
    """

    masked_image: np.ndarray  # NaN where missing
    mask: np.ndarray  # True = missing
    info: ImageInfo
    truth: np.ndarray | None = None
    eval_mask: np.ndarray | None = None


def image_seed(base_seed: int, image_id: str) -> int:
    """Return a seed for one image that doesn't depend on processing order.

    Python's built-in hash() changes between runs, so we use a fixed checksum
    (CRC32) of the base seed and the image ID instead.
    """

    return zlib.crc32(f"{base_seed}:{image_id}".encode("utf-8"))


def make_infos(
    dataset: str,
    manifest: dict[str, dict[str, Any]],
    base_seed: int = 0,
) -> dict[str, ImageInfo]:
    """Build one ImageInfo per image from a dataset's manifest."""

    infos = {}
    for image_id, entry in manifest.items():
        mask_kind = str(entry["mask_kind"])
        if mask_kind not in MASK_KINDS:
            raise ValueError(f"{image_id}: unknown mask kind {mask_kind!r}; expected one of {MASK_KINDS}")
        infos[image_id] = ImageInfo(
            dataset=dataset,
            image_id=image_id,
            mask_kind=mask_kind,
            missing_fraction=float(entry["missing_fraction"]),
            seed=image_seed(base_seed, image_id),
        )
    return infos
