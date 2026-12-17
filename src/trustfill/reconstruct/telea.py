"""OpenCV inpainting: Telea (fast marching) and Navier-Stokes.

Both propagate values and edge directions inwards from the hole boundary. They are
fast and keep edges reasonably well in small holes, but have no notion of
uncertainty and tend to smear in large holes. Needs `opencv-python`.

Register in src/trustfill/__init__.py:

    from .reconstruct.telea import reconstruct as telea_reconstruct
    from .reconstruct.telea import reconstruct_ns as ns_reconstruct
    RECONSTRUCTORS["telea"] = telea_reconstruct
    RECONSTRUCTORS["navier_stokes"] = ns_reconstruct
"""

from __future__ import annotations

import numpy as np

from ..interface import ImageInfo

try:
    import cv2
except ImportError:  # the module still imports; calling it explains what to install
    cv2 = None

RADIUS = 3  # inpainting neighbourhood radius in pixels


def _fill(masked_image: np.ndarray, mask: np.ndarray, flag_name: str) -> np.ndarray:
    """Inpaint with one OpenCV method (flag_name: "INPAINT_TELEA" or "INPAINT_NS")."""
    if cv2 is None:
        raise ImportError("telea needs opencv-python-headless (pip install opencv-python-headless)")
    img = np.asarray(masked_image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    out = np.where(mask, 0.0, img)
    if not mask.any() or mask.all():
        return out

    valid = ~mask
    lo, hi = float(img[valid].min()), float(img[valid].max())
    scale = max(hi - lo, 1e-12)
    norm = np.where(valid, (img - lo) / scale, 0.0)  # 0..1 over the observed range

    # Use 16-bit, NOT float32: in some OpenCV builds Telea on float32 silently returns
    # values far outside the data range (no error raised). 16 bits = 1/65535 of the range.
    u16 = np.clip(np.round(norm * 65535.0), 0, 65535).astype(np.uint16)
    filled = cv2.inpaint(u16, mask.astype(np.uint8), RADIUS, getattr(cv2, flag_name)).astype(float) / 65535.0

    out[mask] = filled[mask] * scale + lo
    if not np.isfinite(out[mask]).all():  # safety net: never return NaN at a missing pixel
        out[mask] = np.nan_to_num(out[mask], nan=float(img[valid].mean()))
    return out


def reconstruct(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Telea fast-marching inpainting."""
    return _fill(masked_image, mask, "INPAINT_TELEA")


def reconstruct_ns(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Navier-Stokes inpainting."""
    return _fill(masked_image, mask, "INPAINT_NS")
