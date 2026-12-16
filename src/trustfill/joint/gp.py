"""Gaussian-process (GP) joint method: mean and std from one GP solve.

The height is treated as a random function whose covariance depends only on
the distance ``r`` between two pixels, plus independent measurement noise:

    k(r) = sigma_f^2 * (1 + sqrt(3) r / l) * exp(-sqrt(3) r / l)  +  sigma_n^2 * [r == 0]

    sigma_f : how much the height varies
    l       : length scale, roughly how far (pixels) heights stay related
    sigma_n : measurement noise

This Matern (nu = 3/2) kernel allows rougher surfaces and sharper edges than the
smooth squared-exponential kernel. The three settings are fitted to each image
by maximum likelihood on its own observed pixels; there is no training data.

Given observed heights ``y``, the prediction at a missing pixel ``x*`` is

    mean(x*) = k*^T (K + sigma_n^2 I)^-1 y
    var(x*)  = k(0) - k*^T (K + sigma_n^2 I)^-1 k*

The std is small next to observed pixels (close to the measurement noise
sigma_n) and grows towards sqrt(sigma_f^2 + sigma_n^2) far from any
observation, e.g. deep inside a cutoff band, where the mean falls back to the
average observed height.

Approximation: solving with every observed pixel at once (up to ~65 000) is far
too slow, since the cost grows as n^3. The kernel is fitted once per image, then
the image is predicted in 32 x 32 blocks, each conditioned only on the observed
pixels in and around that block.

Runtime: about 5-15 s per 256 x 256 image.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel
from threadpoolctl import threadpool_limits

from ..interface import ImageInfo, Prediction

# Settings for the kernel fit and the block-wise prediction
GP_SETTINGS = {
    "fit_windows": 4,        # random windows used to fit the kernel settings
    "fit_window_size": 40,   # pixels
    "fit_max_points": 1000,  # observed pixels used for the fit
    "block_size": 32,        # prediction block (pixels)
    "margin": 12,            # observed context around each block (pixels)
    "min_train": 100,        # grow the margin until at least this many observed pixels
    "max_train": 1500,       # subsample above this many (cost ~ n^3)
}


def predict(masked_image: np.ndarray, mask: np.ndarray, *, info: ImageInfo) -> Prediction:
    """Return the GP mean and predictive std for one image.

    masked_image: 2-D image in its original units. Missing pixels are NaN.
    mask:         2-D boolean array, True where a pixel is missing.
    info:         facts about the image; info.seed drives the random choices.
    """

    mean, std, _ = gp_predict(masked_image, mask, seed=info.seed)
    return Prediction(mean=mean, std=std)


def _pixel_coords(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """(n, 2) array of pixel coordinates, the GP's input."""

    return np.column_stack([rows, cols]).astype(np.float64)


def _fit_kernel(y: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Kernel:
    """Fit sigma_f, l and sigma_n by maximum likelihood on observed pixels.

    The pixels come from a few random windows, so close pairs (which set the
    length scale) are present.
    """

    height, width = mask.shape
    size = GP_SETTINGS["fit_window_size"]

    # Observed pixels inside random windows
    rows, cols = [], []
    for _ in range(GP_SETTINGS["fit_windows"]):
        top = rng.integers(0, height - size + 1)
        left = rng.integers(0, width - size + 1)
        r, c = np.nonzero(~mask[top:top + size, left:left + size])
        rows.append(r + top)
        cols.append(c + left)
    rows, cols = np.concatenate(rows), np.concatenate(cols)

    # Too few (windows landed in a hole): use random observed pixels instead
    if rows.size < 100:
        rows, cols = np.nonzero(~mask)

    # Cap the number of points, since each likelihood evaluation costs ~ n^3
    if rows.size > GP_SETTINGS["fit_max_points"]:
        keep = rng.choice(rows.size, GP_SETTINGS["fit_max_points"], replace=False)
        rows, cols = rows[keep], cols[keep]

    kernel = (ConstantKernel(1.0, (1e-2, 1e2))
              * Matern(length_scale=5.0, length_scale_bounds=(0.5, 100.0), nu=1.5)
              + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=0)
    # On very smooth images the noise level ends at its lower bound and sklearn
    # warns about it for every image; the fit is still usable, so keep quiet.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(_pixel_coords(rows, cols), y[rows, cols])
    return gp.kernel_


def gp_predict(masked_image: np.ndarray, mask: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """GP mean and standard deviation for every pixel, plus the fitted kernel settings.

    Returns ``(mean, std, fitted)``. Observed pixels are kept in ``mean`` and
    ``std`` is zero there. ``fitted`` holds the fitted length scale, signal and
    noise standard deviations (height units) and the run time, for analysis.
    """

    # The GP does many small matrix solves. Letting numpy's maths library use
    # many threads for each one is about 3x slower than using one thread.
    with threadpool_limits(limits=1):
        return _gp_solve(masked_image, mask, seed)


def _gp_solve(masked_image: np.ndarray, mask: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The work behind gp_predict (see there)."""

    masked_image = np.asarray(masked_image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    height, width = mask.shape

    # Normalise: y = (x - mu) / s, so the kernel works in units of the image's
    # own spread and the prior mean (0) is the average observed height
    observed_values = masked_image[~mask]
    mu, s = observed_values.mean(), observed_values.std()
    if s == 0.0:
        s = 1.0
    y = np.where(mask, 0.0, (masked_image - mu) / s)

    # Fit the kernel settings once for the whole image
    kernel = _fit_kernel(y, mask, rng)

    mean_norm = y.copy()
    std_norm = np.zeros(mask.shape)
    block = GP_SETTINGS["block_size"]

    # Predict each block that has missing pixels from the observed pixels in
    # and around it (each block is its own small GP solve)
    for top in range(0, height, block):
        for left in range(0, width, block):
            missing_rows, missing_cols = np.nonzero(mask[top:top + block, left:left + block])
            if missing_rows.size == 0:
                continue
            missing_rows, missing_cols = missing_rows + top, missing_cols + left

            # Context window: grow the margin until there is enough observed data
            # (deep inside a cutoff band the nearest observations are far away)
            margin = GP_SETTINGS["margin"]
            while True:
                r0, r1 = max(0, top - margin), min(height, top + block + margin)
                c0, c1 = max(0, left - margin), min(width, left + block + margin)
                train_rows, train_cols = np.nonzero(~mask[r0:r1, c0:c1])
                whole_image = (r0, r1, c0, c1) == (0, height, 0, width)
                if train_rows.size >= GP_SETTINGS["min_train"] or whole_image:
                    break
                margin *= 2
            train_rows, train_cols = train_rows + r0, train_cols + c0

            # Subsample if there are too many, since the solve costs ~ n^3
            if train_rows.size > GP_SETTINGS["max_train"]:
                keep = rng.choice(train_rows.size, GP_SETTINGS["max_train"], replace=False)
                train_rows, train_cols = train_rows[keep], train_cols[keep]

            # Condition on the observed pixels (kernel fixed, no re-fitting) and
            # predict mean and std at the block's missing pixels
            gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=False)
            gp.fit(_pixel_coords(train_rows, train_cols), y[train_rows, train_cols])
            block_mean, block_std = gp.predict(_pixel_coords(missing_rows, missing_cols),
                                               return_std=True)
            mean_norm[missing_rows, missing_cols] = block_mean
            std_norm[missing_rows, missing_cols] = block_std

    # Back to height units; observed pixels are kept exactly. The std includes
    # sigma_n, because the scored truth is itself a noisy measurement.
    mean = np.where(mask, mean_norm * s + mu, masked_image)
    std = np.where(mask, std_norm * s, 0.0)

    # Fitted settings in height units: kernel = C * Matern(l) + White(noise)
    params = kernel.get_params()
    fitted = {
        "length_scale": float(params["k1__k2__length_scale"]),
        "signal_std": float(np.sqrt(params["k1__k1__constant_value"]) * s),
        "noise_std": float(np.sqrt(params["k2__noise_level"]) * s),
        "seconds": time.perf_counter() - started,
    }
    return mean, std, fitted
