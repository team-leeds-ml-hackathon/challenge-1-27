"""Template for an ML method: a model trained beforehand, used like a joint method.

Use this for a network or other model you train outside the pipeline (in
your own folder, with your own training script) and then load to predict.
Like a joint method, one function returns both mean and std. If your model
should instead be trained by the pipeline itself, use
joint/template_trained.py.

How to use it:
1. Copy this file to a new file in this folder, named after your method,
   e.g. ``ml/my_network.py``.
2. Point it at your trained model and write ``is_available`` and ``predict``.
3. Register it in ``src/trustfill/__init__.py`` with two lines:

       from .ml.my_network import predict as my_network_predict
       ML_METHODS["my_network"] = my_network_predict

4. Run ``pytest``.

Rules that differ from joint methods:
- Model weights are never committed (see the repository's CLAUDE.md), so
  ``is_available`` says whether they are on this machine. The tests skip the
  method when it returns False, so ``pytest`` still passes for everyone else.
- The team calibration (trustfill.calibration) does not scale ML methods.
  If your std needs scaling, fit the scale on your own validation data and
  apply it inside ``predict``.
- Heavy libraries such as torch are imported inside ``predict`` (not at the
  top of the file), and it must still run on a CPU.

Don't register this template file itself.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo, Prediction


def is_available() -> bool:
    """True if the trained model (and anything else predict needs) is on this machine."""

    raise NotImplementedError("Check that your model weights exist here.")


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return Prediction(mean, std) for one image; same rules as joint/template_joint.py.

    masked_image: 2-D image in its original units. Missing pixels are NaN.
    mask:         2-D boolean array, True where a pixel is missing.
    info:         facts about the image: info.mask_kind, info.dataset, ...

    mean: 2-D array, same shape, finite at every missing pixel.
    std:  2-D standard deviation (not variance), same shape and units,
          finite and greater than 0 at every missing pixel.
    If the model works on normalised images, undo it before returning.
    Don't change the inputs in place.
    """

    # When done, end with:  return Prediction(mean=mean, std=std)
    raise NotImplementedError("Load your model and predict here.")
