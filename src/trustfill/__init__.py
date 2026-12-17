"""Method registries: the lists of methods the notebook and tests can use.

Each method lives in its own file. This file only imports the methods and
gives each one a name (its "method ID"). See src/trustfill/README.md.
"""

from .joint.gp import predict as gp_predict
from .ml.direct_unet_avg import predict as direct_unet_avg_predict
from .ml.direct_unet_crps import predict as direct_unet_crps_predict
from .ml.mask_specific import predict as mask_specific_predict
from .ml.residual_learning_unet_150ep import predict as residual_learning_unet_150ep_predict
from .ml.residual_learning_unet_150ep_avg import predict as residual_learning_unet_150ep_avg_predict
from .ml.residual_learning_unet_avg import predict as residual_learning_unet_avg_predict
from .ml.residual_learning_unet_crps import predict as residual_learning_unet_crps_predict
from .ml.residual_learning_unet_extra_data import predict as residual_learning_unet_extra_data_predict
from .ml.residual_learning_unet_extra_data_avg import predict as residual_learning_unet_extra_data_avg_predict
from .ml.residual_learning_unet_synthetic_data import predict as residual_learning_unet_synthetic_data_predict
from .ml.residual_learning_unet_synthetic_data_avg import (
    predict as residual_learning_unet_synthetic_data_avg_predict,
)
from .ml.ufrin import predict as ufrin_predict
from .reconstruct.biharmonic import reconstruct as biharmonic_reconstruct
from .reconstruct.harmonic import reconstruct as harmonic_reconstruct
from .reconstruct.kriging import reconstruct as kriging_reconstruct
from .reconstruct.telea import reconstruct as telea_reconstruct
from .reconstruct.telea import reconstruct_ns as navier_stokes_reconstruct
from .uq.baseline import estimate_std as baseline_std
from .uq.disagreement import estimate_std as disagreement_std
from .uq.distance import estimate_std as distance_std
from .uq.roughness import estimate_std as roughness_std

# Reconstruction methods: reconstruct(masked_image, mask, *, info) -> mean
RECONSTRUCTORS = {
    "biharmonic": biharmonic_reconstruct,
    "harmonic": harmonic_reconstruct,
    "kriging": kriging_reconstruct,
    "telea": telea_reconstruct,
    "navier_stokes": navier_stokes_reconstruct,
}

# Uncertainty methods: estimate_std(masked_image, mask, mean, *, info) -> std
# Their std is scaled per mask kind by calibration (trustfill.calibration).
UQ_METHODS = {
    "baseline": baseline_std,
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
}

# Joint methods: predict(masked_image, mask, *, info) -> Prediction(mean, std)
JOINT_METHODS = {
    "gp": gp_predict,
}

# Trained methods: classes with fit(samples) and predict(masked_image, mask, *, info).
# Register the class itself, not an instance.
TRAINED_METHODS = {}

# ML methods: models trained beforehand, outside the pipeline.
# predict(masked_image, mask, *, info) -> Prediction(mean, std), like joint methods.
# Their weights are not in git: each file's is_available() says whether they
# are on this machine. They apply their own std scaling, so the team
# calibration leaves them alone.
ML_METHODS = {
    "residual_learning_unet_crps": residual_learning_unet_crps_predict,
    "residual_learning_unet_avg": residual_learning_unet_avg_predict,
    "ufrin": ufrin_predict,
    "direct_unet_crps": direct_unet_crps_predict,
    "direct_unet_avg": direct_unet_avg_predict,
    "residual_learning_unet_150ep": residual_learning_unet_150ep_predict,
    "residual_learning_unet_extra_data": residual_learning_unet_extra_data_predict,
    "residual_learning_unet_150ep_avg": residual_learning_unet_150ep_avg_predict,
    "residual_learning_unet_extra_data_avg": residual_learning_unet_extra_data_avg_predict,
    "residual_learning_unet_synthetic_data": residual_learning_unet_synthetic_data_predict,
    "residual_learning_unet_synthetic_data_avg": residual_learning_unet_synthetic_data_avg_predict,
    "mask_specific": mask_specific_predict,   # a different model per mask kind
}
