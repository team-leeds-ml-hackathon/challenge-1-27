"""
residual_learning_unet_crps.py: the CRPS-chosen UNet as a joint method for the team pipeline.
Like the Gaussian process (src/trustfill/joint/gp.py), it fills in ONE image
and returns one mean array and one std array, in the image's own units:

    from residual_learning_unet_crps import predict
    mean, std = predict(masked_image, mask, info=info)

    # every image of a dataset, with the pipeline (residual_learning/ on the Python path):
    predictions = run_method(predict, data, infos, method_name="unet")

The trained model is set in CONFIG below (results/<run_name>/<checkpoint>);
change it there, or with residual_learning_unet_crps.CONFIG["run_name"] = "...".

The steps are exactly those of training (training_samples.make_sample),
without the extra mask:
1. normalise the image to 0-1 from its visible pixels:
       x = (z - lo) / (hi - lo),   lo, hi = min and max of the visible pixels
2. biharmonic pre-fill of the missing pixels (utils.biharmonic_fill)
3. UNet: mean and std, in 0-1 units
4. back to the image's units, with the std scale k from calibration.json:
       mean_z = lo + mean (hi - lo)
       std_z  = k std (hi - lo)
   Visible pixels keep their measured values exactly, so the scores are the
   same as in 0-1 units (every metric is divided by the data range).
"""

import json
import os
from typing import NamedTuple

import numpy as np
import torch

from training_samples import denormalise, normalise
from unet_model import UNet, pick_device
from utils import biharmonic_fill

UNET_DIR = os.path.dirname(os.path.abspath(__file__))


CONFIG = {
    "run_name": "unet_main",          # results/<run_name>/ of the trained model
    "checkpoint": "best_model.pt",    # best_model.pt (development) or last_model.pt (final run)
}


class Prediction(NamedTuple):
    """Mean and std images, like trustfill.interface.Prediction: mean, std = predict(...)."""
    mean: np.ndarray
    std: np.ndarray


# =============================================================================
# Loading the trained model (once, then kept for every later image)
# =============================================================================
LOADED = {}     # (run_name, checkpoint) -> (model, std scale, device)


def load_model():
    """The trained (EMA) UNet, its std scale k and the device, loaded on first use."""
    cfg = CONFIG
    key = (cfg["run_name"], cfg["checkpoint"])
    if key not in LOADED:
        device = pick_device()
        run_dir = os.path.join(UNET_DIR, "results", cfg["run_name"])
        # weights_only=False: the file also holds the CONFIG dict; it is our own file
        checkpoint = torch.load(os.path.join(run_dir, cfg["checkpoint"]), map_location=device, weights_only=False)
        model = UNet(base_channels=checkpoint["config"]["base_channels"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()

        with open(os.path.join(run_dir, "calibration.json")) as f:
            std_scale = json.load(f)["std_scale"]
        LOADED[key] = (model, std_scale, device)
    return LOADED[key]


# =============================================================================
# One image: the team pipeline's joint-method interface
# =============================================================================
def predict(masked_image, mask, *, info):
    """
    Mean and std for one image, in its own units.
        masked_image : 2D array, NaN at missing pixels
        mask         : 2D bool array, True = missing
        info         : the pipeline's ImageInfo (not used: the same model for every mask type)
    Returns Prediction(mean, std), both 2D float arrays of the image's shape.
    The inputs are not changed. H and W must divide by 16 (the UNet halves
    them 4 times).
    """
    model, std_scale, device = load_model()
    image = np.asarray(masked_image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    # 1. normalise from the visible pixels, 2. pre-fill the gaps
    x_norm, lo, hi = normalise(np.where(mask, np.nan, image))
    prefill = biharmonic_fill(x_norm, mask).astype(np.float32)

    # 3. UNet: input (1, 2, H, W) = pre-filled image and mask
    x = torch.tensor(np.stack([prefill, mask.astype(np.float32)]))[None].to(device)
    with torch.no_grad():
        mean, std = model(x)
    mean, std = mean[0, 0].cpu().numpy(), std[0, 0].cpu().numpy()

    # 4. back to the image's units, std scaled by k
    mean = denormalise(mean.astype(np.float64), lo, hi)
    mean[~mask] = image[~mask]                 # measured pixels exactly as given
    std = std_scale * std.astype(np.float64) * (hi - lo)
    return Prediction(mean=mean, std=std)
