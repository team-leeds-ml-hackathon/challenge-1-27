"""Method registries: the lists of methods the notebook and tests can use.

Each method lives in its own file. This file only imports the methods and
gives each one a name (its "method ID"). See src/trustfill/README.md.
"""

from .reconstruct.biharmonic import reconstruct as biharmonic_reconstruct
from .reconstruct.gp import reconstruct as gp_reconstruct
from .reconstruct.harmonic import reconstruct as harmonic_reconstruct
from .reconstruct.telea import reconstruct as telea_reconstruct
from .uq.baseline import estimate_std as baseline_std
from .uq.disagreement import estimate_std as disagreement_std
from .uq.distance import estimate_std as distance_std
from .uq.roughness import estimate_std as roughness_std

# Reconstruction methods: reconstruct(masked_image, mask, *, info) -> mean
RECONSTRUCTORS = {
    "biharmonic": biharmonic_reconstruct,
    "harmonic": harmonic_reconstruct,
    "gp": gp_reconstruct,
    "telea": telea_reconstruct,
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
JOINT_METHODS = {}

# Trained methods: classes with fit(samples) and predict(masked_image, mask, *, info).
# Register the class itself, not an instance.
TRAINED_METHODS = {}