"""Method registries: the lists of methods the notebook and tests can use.

Each method lives in its own file. This file only imports the methods and
gives each one a name (its "method ID"). See src/trustfill/README.md.
"""

from .reconstruct.biharmonic import reconstruct as biharmonic_reconstruct
from .uq.baseline import load_calibrated_alpha, make_calibrated_baseline
from .uq.disagreement import estimate_std as disagreement_std
from .uq.distance import estimate_std as distance_std
from .uq.roughness import estimate_std as roughness_std

# Reconstruction methods: reconstruct(masked_image, mask, *, info) -> mean
RECONSTRUCTORS = {
    "biharmonic": biharmonic_reconstruct,
}

# Uncertainty methods: estimate_std(masked_image, mask, mean, *, info) -> std
# UQ methods must not import or depend on the baseline module.
UQ_METHODS = {
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
}

# Joint methods: predict(masked_image, mask, *, info) -> Prediction(mean, std)
JOINT_METHODS = {}

# Trained methods: classes with fit(samples) and predict(masked_image, mask, *, info).
# Register the class itself, not an instance.
TRAINED_METHODS = {}

# The calibrated baseline is per reconstruction method. The notebook binding
# rebinds it for the currently selected reconstructor; this package-level
# registration provides the biharmonic default for direct imports.
try:
    _baseline_alpha = load_calibrated_alpha("biharmonic", "baseline")
except (FileNotFoundError, KeyError):
    _baseline_alpha = None
if _baseline_alpha is not None:
    UQ_METHODS["baseline"] = make_calibrated_baseline(_baseline_alpha)
