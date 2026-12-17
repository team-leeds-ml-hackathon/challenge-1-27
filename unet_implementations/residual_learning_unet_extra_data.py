"""
residual_learning_unet_extra_data.py: the residual UNet trained with 71 extra openly
licensed thin-film AFM scans (training only), otherwise Luke's recipe (75 epochs,
chosen on CRPS), as a joint method for the team pipeline (training run
daniel_C_extra_data, experiments/daniel/train_queue.py).

The extra scans (downloaded by experiments/daniel/add_extra_scans.py, not in git):
- figshare 11353655, CsPbBr3 films (CC0)
- Zenodo 23348710, La-doped BaSnO3 films (CC BY 4.0)
- Zenodo 4641090, latex films (CC0)
The validation scans are the same 23 real scans as the other UNets.

Like the Gaussian process (src/trustfill/joint/gp.py), it fills in ONE image
and returns one mean array and one std array, in the image's own units:

    from residual_learning_unet_extra_data import predict
    mean, std = predict(masked_image, mask, info=info)

The trained model is in models/residual_learning_unet_extra_data/ (model.pt, git-ignored,
and calibration.json with the std scale k). The steps are in unet_runner.py.
"""

from unet_runner import predict_with

CONFIG = {
    "model_dir": "models/residual_learning_unet_extra_data",   # model.pt + calibration.json, inside unet_implementations/
}


def predict(masked_image, mask, *, info):
    """
    Mean and std for one image, in its own units: Prediction(mean, std).
    info (the pipeline's ImageInfo) is not used: the same model for every mask type.
    """
    return predict_with(CONFIG["model_dir"], masked_image, mask)
