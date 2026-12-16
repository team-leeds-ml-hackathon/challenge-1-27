"""Template for a new UQ (uncertainty quantification) method.

Copy this file to ``<method_id>.py`` in this directory (``src/trustfill/uq/``),
implement ``estimate_std``, and register the resulting function in
``src/trustfill/__init__.py``:

    from .uq.<method_id> import estimate_std as <method_id>_std
    METHODS["<method_id>"] = <method_id>_std

Do not import or register this template file itself. Your UQ method must be
independent of the baseline: do not import ``uq/baseline.py`` or the baseline
calibration, and do not encode baseline mask-kind factors.
"""

from __future__ import annotations

import numpy as np


def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    mask_kind: str,
) -> np.ndarray:
    """Estimate a per-pixel standard deviation map for one reconstruction.

    Parameters
    ----------
    masked_image:
        Two-dimensional image in the original physical units. Observed pixels
        are finite. Missing pixels are represented by NaN.
    mask:
        Two-dimensional boolean array using the official convention:
        ``True`` marks a missing pixel and ``False`` marks an observed pixel.
    mean:
        The full reconstructed mean image returned by an inpainting method.
        It has the same shape and units as ``masked_image``.
    mask_kind:
        Official mask-type string for this image, such as ``"scan_lines"``,
        ``"random_lines"``, ``"lakes"``, ``"blobs"``, ``"dropped_pixels"``, or
        ``"cutoff"``.

    Returns
    -------
    std:
        Two-dimensional standard deviation map with the same shape and units as
        ``masked_image``. It must be finite, positive at missing pixels, and
        zero outside the missing mask. Return standard deviation, not variance.

    Notes
    -----
    Do not modify ``masked_image``, ``mask``, or ``mean`` in place. Perform any
    method-specific normalization inside your method and return values in the
    input units.
    """

    raise NotImplementedError("Implement the uncertainty method here.")
