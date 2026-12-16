"""Template for a joint method: one function returns both mean and std.

Use this when your method naturally gives both at once, e.g. an ensemble of
fills (mean and spread), a Gaussian process, or a network with a variance
output. If your method needs to learn from data first, use
template_trained.py instead.

How to use it:
1. Copy this file to a new file in this folder, named after your method,
   e.g. ``joint/my_ensemble.py``.
2. Write the body of ``predict`` below.
3. Register it in ``src/trustfill/__init__.py`` with two lines:

       from .joint.my_ensemble import predict as my_ensemble_predict
       JOINT_METHODS["my_ensemble"] = my_ensemble_predict

4. Run ``pytest``.

Don't register this template file itself.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo, Prediction


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return Prediction(mean, std) for one image.

    masked_image: 2-D image in its original units. Missing pixels are NaN.
    mask:         2-D boolean array, True where a pixel is missing.
    info:         facts about the image: info.mask_kind, info.dataset,
                  info.seed (use it for any randomness), ...

    mean: 2-D array, same shape, finite at every missing pixel.
    std:  2-D standard deviation (not variance), same shape and units,
          finite and greater than 0 at every missing pixel.
    The pipeline puts back the observed pixels in mean and sets std to 0
    there. Don't change the inputs in place.
    """

    # When done, end with:  return Prediction(mean=mean, std=std)
    raise NotImplementedError("Write your joint method here.")
