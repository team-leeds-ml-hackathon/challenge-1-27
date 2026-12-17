"""
residual_learning_unet_synthetic_data_avg.py: the residual UNet trained with Priyanga's synthetic AFM images, chosen on the equally weighted 9-metric average
(revalidate_unet_avg.py),
as a joint method for the team pipeline (training run daniel_E_fake_data, re-validated into daniel_E_fake_data_avg).

Like the Gaussian process (src/trustfill/joint/gp.py), it fills in ONE image
and returns one mean array and one std array, in the image's own units:

    from residual_learning_unet_synthetic_data_avg import predict
    mean, std = predict(masked_image, mask, info=info)

The trained model is in models/residual_learning_unet_synthetic_data_avg/ (model.pt, git-ignored, and
calibration.json with the std scale k). The steps are in unet_runner.py.
"""

from unet_runner import predict_with

CONFIG = {
    "model_dir": "models/residual_learning_unet_synthetic_data_avg",   # model.pt + calibration.json, inside unet_implementations/
}


def predict(masked_image, mask, *, info):
    """
    Mean and std for one image, in its own units: Prediction(mean, std).
    info (the pipeline's ImageInfo) is not used: the same model for every mask type.
    """
    return predict_with(CONFIG["model_dir"], masked_image, mask)
