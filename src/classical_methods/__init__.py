"""Method registries for classical inpainting and uncertainty quantification.

UQ means uncertainty quantification. Each method lives in its own module and
exposes one standard function. This file only imports the functions and maps
method IDs to them; it must not contain method implementations.

The UQ methods are independent of the baseline. The baseline uses calibrated
residual-error scaling and contains no mask-kind factors. Its alpha is loaded
from ``calibration_params.json`` for the current reconstructor.
"""

from .biharmonic import reconstruct as biharmonic_reconstruct
from .gp import reconstruct as gp_reconstruct
from .uq_baseline import load_calibrated_alpha, make_calibrated_baseline
from .uq_disagreement import estimate_std as disagreement_std
from .uq_distance import estimate_std as distance_std
from .uq_gp import estimate_std as gp_std
from .uq_roughness import estimate_std as roughness_std

# Registration requirement for a new inpainting method:
#   from .<module> import reconstruct as <method>_reconstruct
#   RECONSTRUCTORS["<method>"] = <method>_reconstruct
RECONSTRUCTORS = {
    "biharmonic": biharmonic_reconstruct,
    "gp": gp_reconstruct,
}

# Registration requirement for a new UQ method:
#   from .uq_<module> import estimate_std as <method>_std
#   METHODS["<method>"] = <method>_std
#
# UQ methods must not import or depend on the baseline module.
METHODS = {
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
    "gp": gp_std,
}

# The calibrated baseline is per reconstruction method. The notebook binding
# rebinds it for the currently selected reconstructor; this package-level
# registration provides the biharmonic default for direct imports.
try:
    _baseline_alpha = load_calibrated_alpha("biharmonic", "baseline")
except (FileNotFoundError, KeyError):
    _baseline_alpha = None
if _baseline_alpha is not None:
    METHODS["baseline"] = make_calibrated_baseline(_baseline_alpha)

# Backward-compatible dictionary alias for the UQ registry.
UQ_METHODS = METHODS

__all__ = [
    "METHODS",
    "RECONSTRUCTORS",
    "UQ_METHODS",
    "biharmonic_reconstruct",
    "disagreement_std",
    "distance_std",
    "gp_reconstruct",
    "gp_std",
    "roughness_std",
]
