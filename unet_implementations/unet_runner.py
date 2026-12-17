"""
unet_runner.py: loads a trained UNet from models/<name>/ and fills in one
image with it. The shared steps behind the four model files:

    residual_learning_unet_crps.py   residual UNet, chosen on CRPS
    residual_learning_unet_avg.py    residual UNet, chosen on the 9-metric average
    direct_unet_crps.py              direct (non-residual) UNet, chosen on CRPS
    direct_unet_avg.py               direct UNet, chosen on the 9-metric average

Each of them only names its folder in models/ and calls predict_with. A
model folder holds model.pt (the weights, git-ignored) and calibration.json
(the std scale k); run_unet_training.py with CONFIG["save_to_models"] = True
puts them there. Whether the UNet is residual or direct is read from model.pt.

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
from unet_model import load_unet, pick_device
from utils import biharmonic_fill

UNET_DIR = os.path.dirname(os.path.abspath(__file__))


class Prediction(NamedTuple):
    """Mean and std images, like trustfill.interface.Prediction: mean, std = predict(...)."""
    mean: np.ndarray
    std: np.ndarray


# =============================================================================
# Loading a trained model (once, then kept for every later image)
# =============================================================================
LOADED = {}     # (model_dir, model_file) -> (model, std scale, device)


def load_model(model_dir, model_file="model.pt"):
    """
    The trained (EMA) UNet in model_dir (inside unet_implementations/), its std
    scale k and the device. model_file can name another weights file in the
    same folder, e.g. "best_model.pt" or "last_model.pt" in a results/ run.
    """
    key = (model_dir, model_file)
    if key not in LOADED:
        device = pick_device()
        folder = os.path.join(UNET_DIR, model_dir)
        model, _ = load_unet(os.path.join(folder, model_file), device)   # residual or direct, as trained
        with open(os.path.join(folder, "calibration.json")) as f:
            std_scale = json.load(f)["std_scale"]
        LOADED[key] = (model, std_scale, device)
    return LOADED[key]


# =============================================================================
# One image: the team pipeline's joint-method interface
# =============================================================================
def predict_with(model_dir, masked_image, mask, model_file="model.pt"):
    """
    Mean and std for one image, in its own units, with the model in model_dir
    (model_file: the weights file in it, see load_model).
        masked_image : 2D array, NaN at missing pixels
        mask         : 2D bool array, True = missing
    Returns Prediction(mean, std), both 2D float arrays of the image's shape.
    The inputs are not changed. H and W must divide by 16 (the UNet halves
    them 4 times).
    """
    model, std_scale, device = load_model(model_dir, model_file)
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
