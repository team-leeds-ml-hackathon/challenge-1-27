"""Hard-mask sampling for the U-FRIN Hard-mask FT experiment.

The target cutoff masks all miss exactly the bottom 77 rows (179-255). The
fine-tune therefore centres its cutoff distribution on that real geometry,
with a small amount of variation around it, instead of the exploratory
16-96 fallback in the original plan. Lakes are stratified so that half of the
sampled lake masks contain an interior point more than 16 pixels from the
nearest known pixel; this matches the scale of the target lake masks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from trustfill.interface import MASK_KINDS

from .data import augment_mask, pick_mask

DEFAULT_FINETUNE_PROBABILITIES = {
    "cutoff": 0.35,
    "lakes": 0.30,
    "scan_lines": 0.12,
    "blobs": 0.09,
    "random_lines": 0.07,
    "dropped_pixels": 0.07,
}

# The real target cutoff masks are 77 rows (30.08 % of the image).
ACTUAL_CUTOFF_DEPTH = 77
DEEP_LAKE_THRESHOLD = 16.0


def actual_cutoff_depth(rng: np.random.Generator) -> int:
    """Sample a cutoff depth around the real target band of 77 rows."""

    value = rng.random()
    if value < 0.60:
        return ACTUAL_CUTOFF_DEPTH
    if value < 0.80:
        return int(rng.integers(65, 77))  # 65..76
    return int(rng.integers(78, 97))  # 78..96


def planned_cutoff_depth(rng: np.random.Generator) -> int:
    """The exploratory 16-96 distribution from the first plan (for reference)."""

    value = rng.random()
    if value < 0.20:
        return int(rng.integers(16, 33))
    if value < 0.60:
        return int(rng.integers(33, 65))
    return int(rng.integers(65, 97))


def make_cutoff_mask(height: int, width: int, depth: int) -> np.ndarray:
    """Create a cutoff mask with ``depth`` missing rows at the bottom."""

    if depth <= 0 or depth >= height:
        raise ValueError(f"depth must be in (0, {height}), got {depth}")
    mask = np.zeros((height, width), dtype=bool)
    mask[-depth:, :] = True
    return mask


def lake_inner_depths(masks: Sequence[np.ndarray]) -> np.ndarray:
    """Maximum distance-to-known inside each lake mask."""

    return np.asarray(
        [float(distance_transform_edt(np.asarray(mask, dtype=bool)).max()) for mask in masks]
    )


@dataclass
class HardMaskSampler:
    """Weighted mask-kind sampler with hard cutoff/lake geometry.

    Parameters
    ----------
    templates:
        Official mask templates by mask kind.
    probabilities:
        Sampling probabilities for the six mask kinds. They must sum to one;
        kinds with probability zero may be omitted.
    """

    templates: Mapping[str, Sequence[np.ndarray]]
    probabilities: Mapping[str, float] = None  # type: ignore[assignment]
    deep_threshold: float = DEEP_LAKE_THRESHOLD
    cutoff_mode: str = "actual"
    deep_lake_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.probabilities is None:
            self.probabilities = dict(DEFAULT_FINETUNE_PROBABILITIES)
        probabilities = {kind: float(self.probabilities.get(kind, 0.0)) for kind in MASK_KINDS}
        unknown = set(self.probabilities) - set(MASK_KINDS)
        if unknown:
            raise ValueError(f"unknown mask kind(s): {sorted(unknown)}")
        if any(value < 0.0 or not np.isfinite(value) for value in probabilities.values()):
            raise ValueError("mask probabilities must be finite and non-negative")
        total = sum(probabilities.values())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"mask probabilities must sum to 1, got {total}")
        if not 0.0 <= self.deep_lake_fraction <= 1.0:
            raise ValueError("deep_lake_fraction must be in [0, 1]")
        if self.cutoff_mode not in {"actual", "planned"}:
            raise ValueError("cutoff_mode must be 'actual' or 'planned'")
        if self.cutoff_mode == "actual":
            self._cutoff_depth = actual_cutoff_depth
        else:
            self._cutoff_depth = planned_cutoff_depth
        self._probabilities = probabilities
        self.kinds = tuple(kind for kind in MASK_KINDS if probabilities[kind] > 0.0)

        for kind in self.kinds:
            if not self.templates.get(kind):
                raise ValueError(f"no templates supplied for sampled mask kind {kind!r}")

        lakes = list(self.templates.get("lakes", ()))
        if lakes:
            depths = lake_inner_depths(lakes)
            self.deep_lakes = [mask for mask, depth in zip(lakes, depths) if depth > self.deep_threshold]
            self.shallow_lakes = [mask for mask, depth in zip(lakes, depths) if depth <= self.deep_threshold]
        else:
            self.deep_lakes = []
            self.shallow_lakes = []
        if self.deep_lakes and self.shallow_lakes:
            self._deep_lake_fraction = self.deep_lake_fraction
        elif self.deep_lakes:
            self._deep_lake_fraction = 1.0
        else:
            self._deep_lake_fraction = 0.0

        first_template = next(
            (np.asarray(mask) for kind in self.kinds for mask in self.templates.get(kind, ()) if mask is not None),
            None,
        )
        if first_template is None:
            raise ValueError("at least one non-empty template is required")
        self._shape = first_template.shape

    def sample(self, rng: np.random.Generator) -> tuple[str, np.ndarray]:
        """Return one sampled ``(kind, mask)`` pair."""

        kind_index = int(rng.choice(len(self.kinds), p=[self._probabilities[kind] for kind in self.kinds]))
        kind = self.kinds[kind_index]
        if kind == "cutoff":
            depth = self._cutoff_depth(rng)
            mask = make_cutoff_mask(self._shape[0], self._shape[1], depth)
            mask = augment_mask(mask, "cutoff", rng)
        elif kind == "lakes":
            if rng.random() < self._deep_lake_fraction and self.deep_lakes:
                pool = self.deep_lakes
            elif self.shallow_lakes:
                pool = self.shallow_lakes
            else:
                pool = self.deep_lakes or list(self.templates["lakes"])
            mask = np.asarray(pool[int(rng.integers(len(pool)))], dtype=bool)
            mask = augment_mask(mask, "lakes", rng)
        else:
            mask = pick_mask(self.templates, kind, rng, augment=True)
        return kind, np.ascontiguousarray(mask, dtype=bool)
