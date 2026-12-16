"""Template for a new inpainting (reconstruction) method.

Copy this file to ``<method_id>.py`` in this directory (``src/trustfill/reconstruct/``),
implement ``reconstruct``, and register the resulting function in
``src/trustfill/__init__.py``:

    from .reconstruct.<method_id> import reconstruct as <method_id>_reconstruct
    RECONSTRUCTORS["<method_id>"] = <method_id>_reconstruct

Do not import or register this template file itself.
"""

from __future__ import annotations

import numpy as np


def reconstruct(masked_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill missing pixels and return the full mean image.

    Parameters
    ----------
    masked_image:
        Two-dimensional image in the original physical units. Observed pixels
        are finite. Missing pixels are represented by NaN.
    mask:
        Two-dimensional boolean array using the official convention:
        ``True`` marks a missing pixel and ``False`` marks an observed pixel.

    Returns
    -------
    mean:
        Two-dimensional NumPy array with the same shape and units as
        ``masked_image``. Missing pixels are filled. Observed pixels must be
        preserved, and the result must be finite everywhere.

    Notes
    -----
    Do not modify ``masked_image`` or ``mask`` in place. Perform any
    method-specific normalization inside your method, then return values in the
    input units. Keep the official image IDs, shapes, and spatial resolution
    unchanged.
    """

    raise NotImplementedError("Implement the inpainting method here.")
