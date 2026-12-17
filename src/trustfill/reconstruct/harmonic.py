"""Harmonic (Laplace) fill.

Each missing pixel becomes the average of its four neighbours, solved for all
missing pixels at once as a sparse linear system. The result is the smoothest
membrane stretched across the hole: no overshoot, but it flattens ridges and
cannot continue a gradient into a large hole (biharmonic can).

Register in src/trustfill/__init__.py:

    from .reconstruct.harmonic_fill import reconstruct as harmonic_reconstruct
    RECONSTRUCTORS["harmonic"] = harmonic_reconstruct
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..interface import ImageInfo

_EPS = 1e-8  # tiny pull toward the observed mean; keeps holes with no data neighbours solvable


def reconstruct(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Fill the missing pixels with the Laplace solution; return the full image."""
    img = np.asarray(masked_image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    n = int(mask.sum())
    out = np.where(mask, 0.0, img)
    if n == 0:
        return out
    if n == mask.size:
        return out  # nothing observed: nothing to interpolate from

    centre = float(img[~mask].mean())  # solve on centred data so the regulariser is harmless
    obs = np.where(mask, 0.0, img - centre)

    idx = -np.ones((h, w), dtype=int)
    idx[mask] = np.arange(n)
    ys, xs = np.nonzero(mask)
    deg = np.zeros(n)
    b = np.zeros(n)
    rows, cols = [], []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = ys + dy, xs + dx
        ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)  # image edge = no neighbour (flat edge)
        i = idx[ys[ok], xs[ok]]
        ny, nx = ny[ok], nx[ok]
        deg += np.bincount(i, minlength=n)
        unknown = mask[ny, nx]
        rows.append(i[unknown])
        cols.append(idx[ny[unknown], nx[unknown]])
        b += np.bincount(i[~unknown], weights=obs[ny[~unknown], nx[~unknown]], minlength=n)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    a = sparse.coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    a = a + sparse.diags(deg + _EPS)
    out[mask] = spsolve(a.tocsc(), b) + centre
    return out
