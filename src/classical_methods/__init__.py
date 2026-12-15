"""Reference classical reconstruction and uncertainty methods."""

from .classical1 import reconstruct as biharmonic_reconstruct
from .uncertainty import estimate_std as baseline_std
from .uq_disagreement import estimate_std as disagreement_std
from .uq_distance import estimate_std as distance_std
from .uq_roughness import estimate_std as roughness_std

RECONSTRUCTORS = {"biharmonic": biharmonic_reconstruct}

METHODS = {
    "baseline": baseline_std,
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
}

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
