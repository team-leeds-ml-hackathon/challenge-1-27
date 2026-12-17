"""
direct_unet_crps.py: the direct (non-residual) UNet (the mean is predicted directly,
from the same input and data), chosen on CRPS,
as a joint method for the team pipeline (training run unet_direct).

Like the Gaussian process (src/trustfill/joint/gp.py), it fills in ONE image
and returns one mean array and one std array, in the image's own units:

    from direct_unet_crps import predict
    mean, std = predict(masked_image, mask, info=info)

The trained model is in models/direct_unet_crps/ (model.pt, git-ignored, and
calibration.json with the std scale k). The steps are in unet_runner.py.
"""

from unet_runner import predict_with

CONFIG = {
    "model_dir": "models/direct_unet_crps",   # model.pt + calibration.json, inside unet_implementations/
}


def predict(masked_image, mask, *, info):
    """
    Mean and std for one image, in its own units: Prediction(mean, std).
    info (the pipeline's ImageInfo) is not used: the same model for every mask type.
    """
    return predict_with(CONFIG["model_dir"], masked_image, mask)
