"""Template for a new reconstruction (inpainting) method.

How to use it:
1. Copy this file to a new file in this folder, named after your method,
   e.g. ``reconstruct/my_fill.py``.
2. Write the body of ``reconstruct`` below.
3. Register it in ``src/trustfill/__init__.py`` with two lines:

       from .reconstruct.my_fill import reconstruct as my_fill_reconstruct
       RECONSTRUCTORS["my_fill"] = my_fill_reconstruct

4. Run ``pytest``.

Don't register this template file itself.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo


def reconstruct(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Fill the missing pixels and return the full image (the "mean").

    masked_image: 2-D image in its original units. Missing pixels are NaN.
    mask:         2-D boolean array, True where a pixel is missing.
    info:         facts about the image: info.mask_kind, info.dataset,
                  info.seed (use it for any randomness), ...

    Return a 2-D array with the same shape. It must be finite at every
    missing pixel. Observed pixels are put back by the pipeline, so you don't
    need to copy them yourself. Don't change the inputs in place.
    """

    raise NotImplementedError("Write your reconstruction method here.")
