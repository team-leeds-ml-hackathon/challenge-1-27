"""
metrics.py: the 9 server metrics for any (mean, std) prediction, plus one
equally weighted average score, so models can be compared locally.

    from metrics import score_image, score_samples, reference_for_samples, average_score
    row = score_image(truth, mean, std, scored)      # 9 metrics for one image
    model = score_samples(samples, means, stds)      # one row per sample
    ref = score_samples(samples, *reference_for_samples(samples))
    score, table = average_score(model, ref)         # < 1 = better than the reference

The metrics follow supplied_materials/Introduction.md:
    nrmse        RMSE / data range                                     lower is better
    nmae         MAE / data range                                      lower is better
    psnr         10 log10(data range^2 / MSE), in dB                   higher is better
    ssim         structural similarity map, averaged over scored pixels  higher is better
    pearson      correlation of mean with truth                        higher is better
    crps         mean Gaussian CRPS / data range                       lower is better
    calib_error  mean |coverage - nominal| at 50, 80, 90 and 95 %      lower is better
    coverage_90  share of pixels with |truth - mean| <= 1.645 std      closest to 0.90
    unc_err_corr correlation of std with |truth - mean|                higher is better
Only the scored pixels count (the missing ones). data range = max - min of the
whole true image, as the server uses. Like the server, metrics are averaged
per mask type, then over mask types, so every mask type counts equally.

The server's code is not public, so small details (SSIM window, float
precision) may differ from it; the numbers are for comparing models, not for
matching the server exactly.

Average score (equal weighting): the metrics have different units, so each
is first turned into an "error" where 0 is perfect, and divided by the same
error of a reference prediction on the same samples (biharmonic fill +
a constant std per image). The score is the mean of these 9 ratios:
    1.0 = as good as the reference on average, lower is better.
"""

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from skimage.metrics import structural_similarity


CONFIG = {
    "frame_shape": (256, 256),                  # the challenge images' size
    "nominal_coverages": (0.50, 0.80, 0.90, 0.95),
    "ssim_window": 7,                           # skimage's default window (pixels)
    # Errors below these count as perfect in the average score, so a reference
    # that happens to land almost exactly on 90 % coverage can't blow up the ratio
    "error_floor": {"coverage_90": 0.01, "calib_error": 0.01},
}

METRICS = ["nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]


# ---------------------------------------------------------------------------
# One image
# ---------------------------------------------------------------------------

def gaussian_crps(error, std):
    """
    CRPS of a Gaussian forecast N(mean, std^2) for each pixel, closed form:
        z = error / std,   error = truth - mean
        CRPS = std * ( z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi) )
    with Phi, phi the standard normal cdf and density.
    """
    z = error / std
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return std * (z * (2 * ndtr(z) - 1) + 2 * density - 1 / np.sqrt(np.pi))


def correlation(a, b):
    """Pearson correlation; 0 if either is constant (as the server reports for a constant std)."""
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def score_image(truth, mean, std, scored):
    """
    The 9 metrics for one image, on its scored pixels.
        truth  : (H, W) true image (NaN allowed where the truth is unknown)
        mean   : (H, W) predicted image
        std    : (H, W) predicted per-pixel uncertainty (> 0)
        scored : (H, W) bool, True = pixel to score (the missing ones)
    All four must have the challenge frame shape (CONFIG["frame_shape"]).
    """
    for name, image in [("truth", truth), ("mean", mean), ("std", std), ("scored", scored)]:
        if np.shape(image) != CONFIG["frame_shape"]:
            raise ValueError(f"{name} has shape {np.shape(image)}, expected {CONFIG['frame_shape']}")

    # float32 first, as the scoring client sends it, then float64 for the maths
    truth = np.asarray(truth, dtype=np.float32).astype(np.float64)
    mean = np.asarray(mean, dtype=np.float32).astype(np.float64)
    std = np.asarray(std, dtype=np.float32).astype(np.float64)
    scored = np.asarray(scored, dtype=bool) & np.isfinite(truth)
    if not scored.any():
        raise ValueError("no scored pixels with a known truth")

    data_range = np.nanmax(truth) - np.nanmin(truth)
    error = truth[scored] - mean[scored]
    abs_error = np.abs(error)
    stds = std[scored]

    # Accuracy
    mse = np.mean(error**2)
    nrmse = np.sqrt(mse) / data_range
    nmae = np.mean(abs_error) / data_range
    psnr = 10 * np.log10(data_range**2 / mse) if mse > 0 else np.inf

    # Structure: SSIM is computed as a map over the whole image (each pixel
    # compares a small window around it), then averaged over the scored pixels.
    # Unknown truth pixels (NaN) are set to the prediction so SSIM can run.
    truth_for_ssim = np.where(np.isfinite(truth), truth, mean)
    _, ssim_map = structural_similarity(truth_for_ssim, mean, data_range=data_range,
                                        win_size=CONFIG["ssim_window"], full=True)
    ssim = np.mean(ssim_map[scored])
    pearson = correlation(mean[scored], truth[scored])

    # Uncertainty: the share of pixels inside the two-sided Gaussian interval
    # mean +- z std, with z = Phi^-1(0.5 + nominal / 2), e.g. 1.645 for 90 %
    coverage_gaps = []
    for nominal in CONFIG["nominal_coverages"]:
        z = ndtri(0.5 + nominal / 2)
        coverage_gaps.append(abs(np.mean(abs_error <= z * stds) - nominal))

    return {
        "nrmse": float(nrmse),
        "nmae": float(nmae),
        "psnr": float(psnr),
        "ssim": float(ssim),
        "pearson": pearson,
        "crps": float(np.mean(gaussian_crps(error, stds)) / data_range),
        "calib_error": float(np.mean(coverage_gaps)),
        "coverage_90": float(np.mean(abs_error <= 1.645 * stds)),
        "unc_err_corr": correlation(stds, abs_error),
    }


# ---------------------------------------------------------------------------
# Many images, and the server-style summary
# ---------------------------------------------------------------------------

def score_samples(samples, means, stds):
    """
    One row of metrics per sample, for the sample dicts of training_samples.py
    (truth = "target", scored pixels = "loss_mask"). means and stds: (N, H, W),
    in the same units as the targets (0-1 normalised for the UNet's samples;
    the metrics are divided by the data range, so the units cancel).
    """
    rows = []
    for sample, mean, std in zip(samples, means, stds):
        row = {"id": sample["id"], "mask_kind": sample["mask_kind"]}
        row.update(score_image(sample["target"], mean, std, sample["loss_mask"]))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(rows):
    """Mean of each metric per mask type, plus an 'overall' row = mean over the mask types."""
    per_kind = rows.groupby("mask_kind")[METRICS].mean()
    per_kind.loc["overall"] = per_kind.mean()
    return per_kind


# ---------------------------------------------------------------------------
# Reference prediction and the equally weighted average score
# ---------------------------------------------------------------------------

def reference_for_samples(samples):
    """
    The reference prediction: mean = the biharmonic pre-fill (the sample's
    "input"), std = the same constant for every image, in units of its data range:
        std_i = c * range_i,   c = mean over the images of the fill's nrmse_i
    One c for all images (not a std per image), so the reference is a plain
    constant-std baseline rather than one tuned to each image's true error.
    Returns (means, stds), each (N, H, W).
    """
    nrmses, ranges = [], []
    for sample in samples:
        scored = sample["loss_mask"] & np.isfinite(sample["target"])
        data_range = np.nanmax(sample["target"]) - np.nanmin(sample["target"])
        rmse = np.sqrt(np.mean((sample["target"][scored] - sample["input"][scored]) ** 2))
        nrmses.append(rmse / data_range)
        ranges.append(data_range)
    c = np.mean(nrmses)

    means = np.stack([sample["input"] for sample in samples])
    stds = np.stack([np.full(sample["input"].shape, c * data_range) for sample, data_range in zip(samples, ranges)])
    return means, stds


def metric_errors(overall):
    """
    Turn each metric into an error where 0 is perfect, so all 9 point the same way:
        nrmse, nmae, crps, calib_error : as they are
        psnr                           : 10^(-psnr / 20)  (an RMSE / range; +6 dB halves it)
        ssim, pearson, unc_err_corr    : 1 - value        (1 is perfect)
        coverage_90                    : |value - 0.90|
    """
    return pd.Series({
        "nrmse": overall["nrmse"],
        "nmae": overall["nmae"],
        "psnr": 10 ** (-overall["psnr"] / 20),
        "ssim": 1 - overall["ssim"],
        "pearson": 1 - overall["pearson"],
        "crps": overall["crps"],
        "calib_error": overall["calib_error"],
        "coverage_90": abs(overall["coverage_90"] - 0.90),
        "unc_err_corr": 1 - overall["unc_err_corr"],
    })


def average_score(model_rows, reference_rows):
    """
    Equally weighted score of a model against the reference, on the same samples:
        ratio_m = max(error_m(model), floor_m) / max(error_m(reference), floor_m)
        score   = mean of ratio_m over the 9 metrics
    using the 'overall' row of summarise (per mask type, then over mask types).
    1.0 = as good as the reference, lower is better.
    Returns (score, table), the table showing every metric, error and ratio.
    """
    model = summarise(model_rows).loc["overall"]
    reference = summarise(reference_rows).loc["overall"]
    floors = pd.Series({m: CONFIG["error_floor"].get(m, 0.0) for m in METRICS})

    model_error = np.maximum(metric_errors(model), floors)
    reference_error = np.maximum(metric_errors(reference), floors)
    ratio = model_error / reference_error

    table = pd.DataFrame({"model": model, "reference": reference,
                          "model_error": model_error, "reference_error": reference_error,
                          "ratio": ratio})
    return float(ratio.mean()), table
