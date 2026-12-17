"""
Classical inpainting with calibrated per-pixel uncertainty (Challenge 1.27, topography).

Idea
----
1. Fill the holes with several classical methods (biharmonic, linear/cubic
   interpolation, Gaussian normalised convolution).
2. mean = average of the methods; the disagreement between them is one source of std.
3. Add a second source of std that grows with distance to the nearest known pixel
   (far from data = more guessing), scaled by the local height variation.
4. Calibrate one scale factor k per mask type by hiding KNOWN pixels with masks taken
   from other images of the same type, so std is honest without spending server calls.

Usage in the notebook
---------------------
    import classical_inpaint as ci
    predictions, k_used = ci.run_all(data, manifest)
    scores = ch.check(predictions, DATASET)
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata
from skimage.restoration import inpaint_biharmonic


# ----------------------------------------------------------------- helpers
def kind_of(manifest, sid):
    """Return the mask_kind of image `sid` (manifest may be a dict or a DataFrame)."""
    try:
        return manifest[sid]["mask_kind"]
    except Exception:
        return manifest.loc[sid, "mask_kind"]


def _normalise(img, mask):
    vis = img[~mask]
    lo, hi = np.nanmin(vis), np.nanmax(vis)
    rng = hi - lo if hi > lo else 1.0
    return (np.where(mask, 0.0, img) - lo) / rng, lo, rng


# ----------------------------------------------------------- fill methods
def fill_biharmonic(img, mask):
    return inpaint_biharmonic(img, mask)


def fill_griddata(img, mask, method="cubic"):
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    known = ~mask
    pts = np.c_[yy[known], xx[known]]
    vals = img[known]
    out = griddata(pts, vals, (yy, xx), method=method)
    near = griddata(pts, vals, (yy, xx), method="nearest")  # fallback outside hull
    out = np.where(np.isnan(out), near, out)
    return np.where(known, img, out)


def fill_gauss(img, mask, sigmas=(1.5, 3, 6, 12, 24, 48)):
    """Normalised convolution; small scale first, larger scales where no data nearby."""
    w = (~mask).astype(float)
    v = np.where(mask, 0.0, img) * w
    out = np.full(img.shape, np.nan)
    for s in sigmas:
        num = ndi.gaussian_filter(v, s, mode="nearest")
        den = ndi.gaussian_filter(w, s, mode="nearest")
        est = np.where(den > 1e-3, num / np.maximum(den, 1e-12), np.nan)
        out = np.where(np.isnan(out), est, out)
    out = np.where(np.isnan(out), v.sum() / max(w.sum(), 1), out)
    return np.where(~mask, img, out)


METHODS = {
    "biharmonic": fill_biharmonic,
    "cubic": lambda i, m: fill_griddata(i, m, "cubic"),
    "gauss": fill_gauss,
}


# ------------------------------------------------------ raw (uncalibrated)
def inpaint_raw(masked, mask, L=10.0):
    """Return mean, raw_std (both in original units)."""
    img, lo, rng = _normalise(masked, mask)
    fills = np.stack([f(img, mask) for f in METHODS.values()])
    mean = fills.mean(0)
    ens_sd = fills.std(0)

    # distance to nearest known pixel
    dist = ndi.distance_transform_edt(mask)

    # local height variation of the known data (asymptote of the uncertainty)
    w = (~mask).astype(float)
    m1 = ndi.gaussian_filter(img * w, 15) / np.maximum(ndi.gaussian_filter(w, 15), 1e-3)
    m2 = ndi.gaussian_filter(img**2 * w, 15) / np.maximum(ndi.gaussian_filter(w, 15), 1e-3)
    loc_sd = np.sqrt(np.maximum(m2 - m1**2, 0))
    loc_sd = np.maximum(loc_sd, 0.2 * img[~mask].std())  # floor in flat regions

    dist_sd = loc_sd * (1 - np.exp(-dist / L))
    raw_sd = np.sqrt(ens_sd**2 + dist_sd**2)

    mean = np.clip(mean, 0, 1)  # keep within the visible data range
    mean = np.where(mask, mean, img)
    raw_sd = np.where(mask, raw_sd, 0.0)
    return mean * rng + lo, raw_sd * rng


# ------------------------------------------------------------ calibration
def calibrate(data, manifest, target=0.90, max_pairs_per_kind=12, seed=0):
    """
    Per mask kind, find k so that coverage at +-1.645*k*raw_std is `target`.
    Known pixels are hidden with masks borrowed from other images of the same kind.
    """
    rng = np.random.default_rng(seed)
    by_kind = {}
    for sid in data:
        by_kind.setdefault(kind_of(manifest, sid), []).append(sid)

    k = {}
    for kind, ids in by_kind.items():
        z = []
        pairs = 0
        order = rng.permutation(len(ids))
        for a in order:
            if pairs >= max_pairs_per_kind or len(ids) < 2:
                break
            sid = ids[a]
            other = ids[(a + 1 + rng.integers(len(ids) - 1)) % len(ids)]
            true_mask = data[sid]["mask"]
            extra = data[other]["mask"] & ~true_mask
            if extra.sum() < 20:
                continue
            truth = data[sid]["masked"]
            test_mask = true_mask | extra
            test_img = np.where(test_mask, np.nan, truth)
            mean, sd = inpaint_raw(test_img, test_mask)
            err = np.abs(mean - truth)[extra]
            s = sd[extra]
            z.append(err / np.maximum(s, 1e-9))
            pairs += 1
        if z:
            z = np.concatenate(z)
            k[kind] = float(np.quantile(z, target) / 1.645)
        else:
            k[kind] = 1.0
    return k


# ----------------------------------------------------------------- driver
def run_all(data, manifest, k=None, verbose=True):
    if k is None:
        k = calibrate(data, manifest)
        if verbose:
            print("calibration scale per mask kind:", {a: round(b, 2) for a, b in k.items()})
    preds = {}
    for sid, s in data.items():
        mean, sd = inpaint_raw(s["masked"], s["mask"])
        sd = sd * k.get(kind_of(manifest, sid), 1.0)
        preds[sid] = {"mean": mean, "std": sd}
    return preds, k
