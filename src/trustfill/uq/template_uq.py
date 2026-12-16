"""Template for a new uncertainty (UQ) method.

A UQ method gets the reconstructed image (the "mean") from a reconstruction
method and says how uncertain each filled pixel is.

How to use it:
1. Copy this file to a new file in this folder, named after your method,
   e.g. ``uq/my_uq.py``.
2. Write the body of ``estimate_std`` below.
3. Register it in ``src/trustfill/__init__.py`` with two lines:

       from .uq.my_uq import estimate_std as my_uq_std
       UQ_METHODS["my_uq"] = my_uq_std

4. Run ``pytest``.

Don't register this template file itself.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    info: ImageInfo,
) -> np.ndarray:
    """Return a standard deviation (not variance) for every pixel.

    masked_image: 2-D image in its original units. Missing pixels are NaN.
    mask:         2-D boolean array, True where a pixel is missing.
    mean:         the full reconstructed image, same shape and units.
    info:         facts about the image: info.mask_kind, info.dataset,
                  info.seed (use it for any randomness), ...

    Return a 2-D array with the same shape, in the same units as the image.
    It must be finite and greater than 0 at every missing pixel. Values at
    observed pixels are set to 0 by the pipeline. Don't change the inputs in
    place.
    """

    raise NotImplementedError("Write your uncertainty method here.")
