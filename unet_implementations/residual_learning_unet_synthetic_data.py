"""
residual_learning_unet_synthetic_data.py: the residual UNet trained with 74 synthetic AFM
images made by Priyanga Gnanasekar (training only), otherwise Luke's recipe (75 epochs,
chosen on CRPS), as a joint method for the team pipeline (training run
daniel_E_fake_data, experiments/daniel/train_queue.py).

The synthetic images (256 x 256, 8-bit grey levels; added by experiments/daniel/add_fake_scans.py,
not in git) imitate the Cardiff boron-doped diamond scans: faceted grains and fine granular
texture. 26 of her 100 images were left out because they carry the names of validation scans.
The validation scans are the same 23 real scans as the other UNets.

Like the Gaussian process (src/trustfill/joint/gp.py), it fills in ONE image
and returns one mean array and one std array, in the image's own units:

    from residual_learning_unet_synthetic_data import predict
    mean, std = predict(masked_image, mask, info=info)

The trained model is in models/residual_learning_unet_synthetic_data/ (model.pt, git-ignored,
and calibration.json with the std scale k). The steps are in unet_runner.py.
"""

from unet_runner import predict_with

CONFIG = {
    "model_dir": "models/residual_learning_unet_synthetic_data",   # model.pt + calibration.json, inside unet_implementations/
}


def predict(masked_image, mask, *, info):
    """
    Mean and std for one image, in its own units: Prediction(mean, std).
    info (the pipeline's ImageInfo) is not used: the same model for every mask type.
    """
    return predict_with(CONFIG["model_dir"], masked_image, mask)
