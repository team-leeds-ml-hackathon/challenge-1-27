"""Biharmonic inpainting (reconstruction) method."""

from __future__ import annotations

import numpy as np
from skimage.restoration import inpaint_biharmonic

from ..interface import ImageInfo


def reconstruct(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Fill missing pixels with biharmonic inpainting.

    Parameters
    ----------
    masked_image:
        Two-dimensional image in the original height units. Pixels selected by
        ``mask`` are missing and represented by NaN.
    mask:
        Boolean array where ``True`` marks a missing pixel.
    info:
        Facts about the image (not used by this method).

    Returns
    -------
    mean:
        A full mean image with the same shape and units as ``masked_image``.
        Observed pixels are preserved exactly and missing pixels are filled.
    """

    masked_image = np.asarray(masked_image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if masked_image.ndim != 2 or mask.shape != masked_image.shape:
        raise ValueError("image and mask must be two-dimensional arrays of the same shape")

    observed = ~mask
    if not observed.any():
        raise ValueError("reconstruction requires at least one observed pixel")
    if not np.isfinite(masked_image[observed]).all():
        raise ValueError("observed image pixels contain non-finite values")

    if not mask.any():
        return masked_image.copy()

    # The solver ignores masked values, but provide finite input to avoid
    # warnings from the underlying linear algebra routines.
    work = masked_image.copy()
    work[mask] = 0.0
    mean = inpaint_biharmonic(work, mask, split_into_regions=True)
    mean = np.asarray(mean, dtype=np.float64)
    mean[observed] = masked_image[observed]
    return mean
