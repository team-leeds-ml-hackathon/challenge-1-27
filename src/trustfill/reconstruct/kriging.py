"""Local Gaussian-process (kriging) fill.

A plane trend is removed, then every missing pixel is predicted from its K nearest
observed pixels with a Matern-3/2 kernel. The length-scale and nugget are chosen
per image by leave-one-out likelihood on observed pixels, so the method adapts to
smooth vs rough images. It continues gradients into holes better than a pure
smoothness fill and also yields a predictive std (see `predict_with_std`).

Register in src/trustfill/__init__.py:

    from .reconstruct.kriging import reconstruct as kriging_reconstruct
    RECONSTRUCTORS["kriging"] = kriging_reconstruct

(Named kriging, not gp: "gp" is the joint Gaussian process in joint/gp.py.)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..interface import ImageInfo

K_NEIGHBOURS = 32
ELLS = (2, 4, 8, 16, 32, 64, 128)   # length-scales tried (pixels)
NUGGETS = (1e-6, 1e-4, 1e-2)        # noise levels tried (relative to image variance)
CHUNK = 2048                        # query pixels solved at once (bounds memory)


def _matern32(d: np.ndarray, ell: float) -> np.ndarray:
    """Matern-3/2 correlation at distance d for length-scale ell."""
    r = np.sqrt(3.0) * d / ell
    return (1.0 + r) * np.exp(-r)


def _krige(
    pts: np.ndarray, r: np.ndarray, d0: np.ndarray, nb: np.ndarray, ell: float, nug: float
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and variance (unit prior variance) from each query's K neighbours."""
    p = pts[nb]                                                    # (B, K, 2)
    dmat = np.linalg.norm(p[:, :, None, :] - p[:, None, :, :], axis=-1)
    c = _matern32(dmat, ell) + nug * np.eye(nb.shape[1])
    k = _matern32(d0, ell)
    wgt = np.linalg.solve(c, k[..., None])[..., 0]
    mean = np.einsum("bk,bk->b", wgt, r[nb])
    var = 1.0 + nug - np.einsum("bk,bk->b", wgt, k)
    return mean, np.maximum(var, 1e-12)


def _fit_hyper(
    pts: np.ndarray, r: np.ndarray, tree: cKDTree, k: int, seed: int, n_probe: int = 800
) -> tuple[float, float]:
    """Pick (length-scale, nugget) by leave-one-out negative log likelihood."""
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(pts), size=min(n_probe, len(pts)), replace=False)
    d, nb = tree.query(pts[probe], k=k + 1)
    d, nb = d[:, 1:], nb[:, 1:]                                    # drop the point itself
    best, best_nll = (8.0, 1e-4), np.inf
    for ell in ELLS:
        for nug in NUGGETS:
            mean, var = _krige(pts, r, d, nb, ell, nug)
            nll = np.mean(0.5 * (np.log(var) + (r[probe] - mean) ** 2 / var))
            if nll < best_nll:
                best, best_nll = (float(ell), nug), nll
    return best


def predict_with_std(masked_image: np.ndarray, mask: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) in original units. std is 0 at observed pixels."""
    img = np.asarray(masked_image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    mean = np.where(mask, 0.0, img)
    std = np.zeros_like(mean)
    if not mask.any():
        return mean, std

    yy, xx = np.nonzero(~mask)
    if len(yy) < 10:                                               # too little data for a GP
        mean[mask] = float(img[~mask].mean()) if len(yy) else 0.0
        return mean, std

    pts = np.column_stack([yy, xx]).astype(float)
    vals = img[~mask]
    k = min(K_NEIGHBOURS, len(pts) - 1)

    design = np.column_stack([np.ones(len(pts)), pts[:, 0] / h, pts[:, 1] / w])   # plane trend
    coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
    resid = vals - design @ coef
    s2 = max(float(resid.var()), 1e-24)
    r = resid / np.sqrt(s2)

    tree = cKDTree(pts)
    ell, nug = _fit_hyper(pts, r, tree, k, seed)

    my, mx = np.nonzero(mask)
    q = np.column_stack([my, mx]).astype(float)
    trend = np.column_stack([np.ones(len(q)), q[:, 0] / h, q[:, 1] / w]) @ coef
    m_out, s_out = np.empty(len(q)), np.empty(len(q))
    for i in range(0, len(q), CHUNK):
        sl = slice(i, i + CHUNK)
        d0, nb = tree.query(q[sl], k=k)
        m_, v_ = _krige(pts, r, d0, nb, ell, nug)
        m_out[sl], s_out[sl] = m_, np.sqrt(v_)

    mean[my, mx] = trend + np.sqrt(s2) * m_out
    std[my, mx] = np.sqrt(s2) * s_out
    return mean, std


def reconstruct(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> np.ndarray:
    """Fill the missing pixels with the local-GP mean; return the full image."""
    mean, _ = predict_with_std(masked_image, mask, seed=int(getattr(info, "seed", 0) or 0))
    return mean
