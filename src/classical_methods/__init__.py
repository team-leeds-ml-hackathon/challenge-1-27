"""Reference classical reconstruction and uncertainty methods.

UQ stands for uncertainty quantification. In this package, a UQ method estimates
a per-pixel standard deviation map for an existing reconstruction. A
reconstructor, by contrast, produces the filled mean image.
"""

from .classical1 import reconstruct as biharmonic_reconstruct
from .uncertainty import estimate_std as baseline_std
from .uq_disagreement import estimate_std as disagreement_std
from .uq_distance import estimate_std as distance_std
from .uq_roughness import estimate_std as roughness_std

# A dictionary mapping reconstruction method IDs to callables:
# reconstruct(image, mask) -> mean image.
RECONSTRUCTORS = {"biharmonic": biharmonic_reconstruct}

# A dictionary mapping UQ (uncertainty quantification) method IDs to callables:
# estimate_std(image, mask, mean, *, mask_kind) -> standard deviation map.
METHODS = {
    "baseline": baseline_std,
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
}

# Backward-compatible dictionary alias for the UQ registry.
UQ_METHODS = METHODS

__all__ = [
    "METHODS",
    "RECONSTRUCTORS",
    "UQ_METHODS",
    "baseline_std",
    "biharmonic_reconstruct",
    "disagreement_std",
    "distance_std",
    "roughness_std",
]
