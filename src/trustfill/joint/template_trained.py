"""Template for a method that learns from data before predicting.

Use this for trained models (e.g. a U-Net with a variance output, a patch
model). The pipeline first calls ``fit`` once with a list of training
samples, then ``predict`` for each image.

How to use it:
1. Copy this file to a new file in this folder, named after your method,
   e.g. ``joint/my_unet.py``, and rename the class.
2. Write ``fit`` and ``predict`` below.
3. Register the class (not an instance) in ``src/trustfill/__init__.py``:

       from .joint.my_unet import MyUNet
       TRAINED_METHODS["my_unet"] = MyUNet

4. Run ``pytest``.

Heavy libraries such as torch must be imported inside ``fit``/``predict``
(not at the top of the file), so the rest of the team can work without them.
Pick the device automatically and make sure it still runs on a CPU.
Don't register this template file itself.
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo, Prediction, Sample


class TrainedMethodTemplate:
    """Rename this class after your method.

    The pipeline creates it with no arguments, e.g. ``TrainedMethodTemplate()``,
    then always calls ``fit`` before ``predict``. If you need settings, add an
    ``__init__`` whose arguments all have defaults, and note them in your PR.
    """

    def fit(self, samples: list[Sample]) -> None:
        """Learn from a list of samples. Called once, before any predict.

        Each sample has masked_image, mask and info, and usually truth and
        eval_mask: the true values and the pixels where they can be compared.
        Samples can come from the challenge images (with extra pixels hidden
        on purpose) or from external images with added masks. Never use
        anything returned by the scoring server.
        """

        raise NotImplementedError("Write your training here.")

    def predict(self, masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
        """Return Prediction(mean, std) for one image; same rules as template_joint.py."""

        raise NotImplementedError("Write your prediction here.")
