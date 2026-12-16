"""Directional extrapolation benchmark for bottom cutoff masks.

This is an analysis-only experiment on the 17 complete external validation
images. It asks whether the visible region contains stable vertical periodicity
that simple directional extrapolators can exploit. U-FRIN is the reference
learned model.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity
from sklearn.linear_model import HuberRegressor

from trustfill.interface import ImageInfo

from .data import (
    DEFAULT_EXTERNAL_DIR,
    TARGET_DATASETS,
    build_external_groups,
    load_external_records,
    read_external_height,
    robust_normalise,
    split_external_records,
)
from .hard_masks import make_cutoff_mask
from .model import coarse_fill
from .predict import load_predictor


# ---------------------------------------------------------------------------
# Four simple baselines
# ---------------------------------------------------------------------------


def _visible_height(mask: np.ndarray) -> int:
    rows = np.where((~mask).any(axis=1))[0]
    if rows.size == 0:
        raise ValueError("mask has no observed pixels")
    return int(rows.max()) + 1


def _restore_observed(prediction: np.ndarray, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.array(prediction, dtype=float, copy=True)
    result[~mask] = image[~mask]
    return result


def predict_normalized_convolution(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """B0: the current U-FRIN coarse fill."""

    normalised, centre, scale = robust_normalise(image, mask)
    observed = np.where(mask, 0.0, normalised).astype(np.float32)
    obs_tensor = torch.from_numpy(observed)[None, None]
    mask_tensor = torch.from_numpy(np.asarray(mask, dtype=bool))[None, None]
    base = coarse_fill(obs_tensor, mask_tensor).detach().cpu().numpy()[0, 0]
    prediction = base.astype(float) * scale + centre
    return _restore_observed(prediction, image, mask)


def predict_boundary_row(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """B1: continue the last visible row downward."""

    visible = _visible_height(mask)
    prediction = np.array(image, dtype=float, copy=True)
    prediction[visible:, :] = image[visible - 1, :]
    return _restore_observed(prediction, image, mask)


def predict_column_trend(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    window: int = 32,
) -> np.ndarray:
    """B2: per-column robust (Theil-Sen style) linear extrapolation."""

    visible = _visible_height(mask)
    window = min(int(window), visible)
    if window < 2:
        return predict_boundary_row(image, mask)
    rows = image[visible - window : visible, :].astype(float)
    x = np.arange(window, dtype=float)
    first, second = np.triu_indices(window, k=1)
    slopes = (rows[first, :] - rows[second, :]) / (x[first] - x[second])[:, None]
    slope = np.median(slopes, axis=0)
    intercept = np.median(rows - slope[None, :] * x[:, None], axis=0)
    prediction = np.array(image, dtype=float, copy=True)
    for offset in range(visible, image.shape[0]):
        row_relative = offset - (visible - window)
        prediction[offset, :] = intercept + slope * row_relative
    return _restore_observed(prediction, image, mask)


def _polynomial_features(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    columns = [x, y]
    if degree >= 2:
        columns.extend([x * y, x * x, y * y])
    if degree >= 3:
        columns.extend([x * x * y, x * y * y, x * x * x, y * y * y])
    return np.column_stack(columns)


def predict_robust_plane(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    window: int = 64,
    degree: int = 1,
) -> np.ndarray:
    """B3: robust 2-D low-order polynomial trend on the last visible rows."""

    visible = _visible_height(mask)
    window = min(int(window), visible)
    if window < 3:
        return predict_boundary_row(image, mask)
    fit = image[visible - window : visible, :].astype(float)
    height, width = fit.shape
    x = np.linspace(-1.0, 1.0, width)[None, :] * np.ones((height, 1))
    y = np.linspace(-1.0, 1.0, height)[:, None] * np.ones((1, width))
    features = _polynomial_features(x.ravel(), y.ravel(), degree)
    model = HuberRegressor(epsilon=1.35, max_iter=500, alpha=0.0)
    model.fit(features, fit.ravel())

    prediction = np.array(image, dtype=float, copy=True)
    for row in range(visible, image.shape[0]):
        relative = (row - (visible - window)) / max(window - 1, 1)
        y_value = 2.0 * relative - 1.0
        x_values = np.linspace(-1.0, 1.0, width)
        y_values = np.full(width, y_value)
        prediction[row, :] = model.predict(
            _polynomial_features(x_values, y_values, degree)
        )
    return _restore_observed(prediction, image, mask)


# ---------------------------------------------------------------------------
# Metrics and directional spectra
# ---------------------------------------------------------------------------


def evaluate_prediction(
    truth: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """NRMSE, Pearson and a masked SSIM-map average on the missing region."""

    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if truth.shape != prediction.shape or truth.shape != mask.shape:
        raise ValueError("truth, prediction and mask must have the same shape")
    data_range = float(truth.max() - truth.min())
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("truth has no finite data range")
    error = prediction[mask] - truth[mask]
    nrmse = float(np.sqrt(np.mean(error**2)) / data_range)

    true_values = truth[mask]
    predicted_values = prediction[mask]
    if float(np.std(true_values)) == 0.0 or float(np.std(predicted_values)) == 0.0:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(true_values, predicted_values)[0, 1])

    _score, ssim_map = structural_similarity(
        truth,
        prediction,
        data_range=data_range,
        full=True,
    )
    ssim = float(ssim_map[mask].mean())
    return {"nrmse": nrmse, "pearson": pearson, "ssim": ssim}


def _detrend_lines(data: np.ndarray, axis: int) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    n = values.shape[axis]
    x = np.arange(n, dtype=float)
    x = x - x.mean()
    x = x / np.sqrt(np.mean(x**2))
    if axis == 0:
        centred = values - values.mean(axis=0, keepdims=True)
        slope = (centred * x[:, None]).sum(axis=0, keepdims=True) / np.sum(x**2)
        return centred - slope * x[:, None]
    centred = values - values.mean(axis=1, keepdims=True)
    slope = (centred * x[None, :]).sum(axis=1, keepdims=True) / np.sum(x**2)
    return centred - slope * x[None, :]


def _average_psd(data: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Average 1-D PSD across lines after linear detrending and Hann windowing."""

    detrended = _detrend_lines(data, axis)
    n = detrended.shape[axis]
    window = np.hanning(n)
    if axis == 0:
        windowed = detrended * window[:, None]
        spectrum = np.fft.rfft(windowed, axis=0)
        power = np.abs(spectrum) ** 2
        power = power.mean(axis=1)
    else:
        windowed = detrended * window[None, :]
        spectrum = np.fft.rfft(windowed, axis=1)
        power = np.abs(spectrum) ** 2
        power = power.mean(axis=0)
    frequencies = np.fft.rfftfreq(n)
    total = float(power.sum())
    if total > 0:
        power = power / total
    return frequencies, power


def _peak(frequencies: np.ndarray, power: np.ndarray) -> tuple[float, float, float]:
    """Return (wavelength, peak fraction, peak/mean ratio) excluding DC."""

    candidates = power[1:]
    if candidates.size == 0:
        return float("nan"), 0.0, 0.0
    index = int(np.argmax(candidates)) + 1
    frequency = float(frequencies[index])
    if frequency <= 0:
        return float("nan"), 0.0, 0.0
    mean_power = float(candidates.mean())
    return (
        float(1.0 / frequency),
        float(candidates[index - 1] / max(float(power.sum()), 1e-12)),
        float(candidates[index - 1] / max(mean_power, 1e-12)),
    )


def _cosine_stability(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 0:
        return 0.0
    return float(np.dot(first, second) / denominator)


def _acf_length(data: np.ndarray, axis: int) -> float:
    detrended = _detrend_lines(data, axis)
    if axis == 0:
        lines = detrended.T
    else:
        lines = detrended
    lengths = []
    threshold = np.exp(-1.0)
    for line in lines:
        if line.size < 4:
            continue
        demeaned = line - line.mean()
        spectrum = np.fft.rfft(demeaned, n=2 * line.size)
        acf = np.fft.irfft(np.abs(spectrum) ** 2)[: line.size]
        if acf[0] <= 0:
            continue
        acf = acf / acf[0]
        below = np.where(acf[1:] <= threshold)[0]
        if below.size:
            lengths.append(float(below[0] + 1))
    if not lengths:
        return float("nan")
    return float(np.median(lengths))


def directional_diagnostics(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """PSD peak, subregion stability and autocorrelation length."""

    visible = _visible_height(mask)
    region = np.asarray(image[:visible, :], dtype=float)
    if region.shape[0] < 8 or region.shape[1] < 8:
        nan = float("nan")
        return {
            "vertical_peak_wavelength_px": nan,
            "vertical_peak_fraction": 0.0,
            "vertical_peak_strength": 0.0,
            "vertical_stability": 0.0,
            "vertical_acf_length_px": nan,
            "horizontal_peak_wavelength_px": nan,
            "horizontal_peak_fraction": 0.0,
            "horizontal_peak_strength": 0.0,
            "horizontal_stability": 0.0,
            "horizontal_acf_length_px": nan,
        }

    v_freq, v_power = _average_psd(region, axis=0)
    h_freq, h_power = _average_psd(region, axis=1)
    v_wavelength, v_fraction, v_strength = _peak(v_freq, v_power)
    h_wavelength, h_fraction, h_strength = _peak(h_freq, h_power)

    middle = region.shape[1] // 2
    if middle >= 4:
        v_left_freq, v_left = _average_psd(region[:, :middle], axis=0)
        v_right_freq, v_right = _average_psd(region[:, middle:], axis=0)
        # In case the two halves have different lengths, the PSDs have
        # different frequency axes; compare the overlapping bins.
        usable = min(len(v_left), len(v_right))
        v_stability = _cosine_stability(v_left[:usable], v_right[:usable])
    else:
        v_stability = 0.0

    row_middle = region.shape[0] // 2
    if row_middle >= 4:
        h_top_freq, h_top = _average_psd(region[:row_middle, :], axis=1)
        h_bottom_freq, h_bottom = _average_psd(region[row_middle:, :], axis=1)
        usable = min(len(h_top), len(h_bottom))
        h_stability = _cosine_stability(h_top[:usable], h_bottom[:usable])
    else:
        h_stability = 0.0

    return {
        "vertical_peak_wavelength_px": v_wavelength,
        "vertical_peak_fraction": v_fraction,
        "vertical_peak_strength": v_strength,
        "vertical_stability": v_stability,
        "vertical_acf_length_px": _acf_length(region, axis=0),
        "horizontal_peak_wavelength_px": h_wavelength,
        "horizontal_peak_fraction": h_fraction,
        "horizontal_peak_strength": h_strength,
        "horizontal_stability": h_stability,
        "horizontal_acf_length_px": _acf_length(region, axis=1),
    }


# ---------------------------------------------------------------------------
# Benchmark driver
# ---------------------------------------------------------------------------


METHODS = ("B0_normconv", "B1_boundary", "B2_coltrend", "B3_plane", "B4_ufrin")


def _predict_all(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    predictor: Any,
    record: Any,
    depth: int,
) -> dict[str, np.ndarray]:
    results = {
        "B0_normconv": predict_normalized_convolution(image, mask),
        "B1_boundary": predict_boundary_row(image, mask),
        "B2_coltrend": predict_column_trend(image, mask, window=32),
        "B3_plane": predict_robust_plane(image, mask, window=64, degree=1),
    }
    masked = image.astype(float, copy=True)
    masked[mask] = np.nan
    info = ImageInfo(
        dataset=record.dataset,
        image_id=record.id,
        mask_kind="cutoff",
        missing_fraction=float(mask.mean()),
        seed=0,
    )
    results["B4_ufrin"] = np.asarray(predictor(masked, mask, info=info).mean, dtype=float)
    return results


def run_benchmark(
    records: Sequence[Any],
    *,
    predictor: Any,
    depths: Sequence[int] = (16, 32, 64, 96),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    directional_rows: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item.id):
        image = read_external_height(record).astype(float)
        for depth in depths:
            mask = make_cutoff_mask(image.shape[0], image.shape[1], int(depth))
            diagnostics = directional_diagnostics(image, mask)
            directional_rows.append(
                {
                    "image_id": record.id,
                    "dataset": record.dataset,
                    "depth": int(depth),
                    **diagnostics,
                }
            )
            predictions = _predict_all(
                image,
                mask,
                predictor=predictor,
                record=record,
                depth=int(depth),
            )
            for method, prediction in predictions.items():
                metrics = evaluate_prediction(image, prediction, mask)
                metric_rows.append(
                    {
                        "image_id": record.id,
                        "dataset": record.dataset,
                        "depth": int(depth),
                        "method": method,
                        **metrics,
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(directional_rows)


def _make_figures(
    metrics: pd.DataFrame,
    directional: pd.DataFrame,
    out_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = (
        metrics.groupby(["depth", "method"])[["nrmse", "pearson", "ssim"]]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for axis, metric in zip(axes, ("nrmse", "pearson", "ssim")):
        for method in METHODS:
            part = summary[summary.method == method].sort_values("depth")
            axis.plot(part["depth"], part[metric], marker="o", label=method)
        axis.set_xlabel("cutoff depth (px)")
        axis.set_title(metric.upper())
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "method_metrics_by_depth.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, title) in zip(
        axes.flat,
        (
            ("vertical_peak_wavelength_px", "vertical peak wavelength"),
            ("vertical_stability", "vertical left/right stability"),
            ("vertical_acf_length_px", "vertical ACF length"),
            ("vertical_peak_strength", "vertical peak strength"),
        ),
    ):
        pivot = directional.pivot_table(index="image_id", columns="depth", values=metric)
        axis.plot([str(d) for d in sorted(directional.depth.unique())], [pivot[d].median() for d in sorted(directional.depth.unique())], marker="o")
        axis.set_xlabel("cutoff depth (px)")
        axis.set_title(title)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "directional_diagnostics_by_depth.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, title) in zip(
        axes.flat,
        (
            ("horizontal_peak_wavelength_px", "horizontal peak wavelength"),
            ("horizontal_stability", "horizontal top/bottom stability"),
            ("horizontal_acf_length_px", "horizontal ACF length"),
            ("horizontal_peak_strength", "horizontal peak strength"),
        ),
    ):
        pivot = directional.pivot_table(index="image_id", columns="depth", values=metric)
        axis.plot([str(d) for d in sorted(directional.depth.unique())], [pivot[d].median() for d in sorted(directional.depth.unique())], marker="o")
        axis.set_xlabel("cutoff depth (px)")
        axis.set_title(title)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "directional_diagnostics_horizontal.png", dpi=130)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Directional cutoff extrapolation benchmark.")
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--run-dir", type=Path, default=Path("results") / "ufrin" / "cpu_seed0")
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "ufrin" / "directional_benchmark")
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 32, 64, 96])
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    records = load_external_records(args.external_dir)
    groups = build_external_groups(records)
    split = split_external_records(records, groups)
    predictor = load_predictor(args.run_dir, device=args.device)
    description = (
        "B0 normalized convolution; B1 last-row boundary continuation; "
        "B2 per-column Theil-Sen trend (last 32 rows); B3 robust 2-D plane "
        "(last 64 rows); B4 U-FRIN."
    )
    print(f"external validation images: {len(split.val)}; {description}", flush=True)

    metrics, directional = run_benchmark(
        split.val, predictor=predictor, depths=args.depths
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out_dir / "metrics_by_image.csv", index=False)
    directional.to_csv(args.out_dir / "directional_by_image.csv", index=False)
    summary = metrics.groupby(["depth", "method"])[["nrmse", "pearson", "ssim"]].mean().reset_index()
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)
    directional_summary = (
        directional.groupby("depth")[
            [
                "vertical_peak_wavelength_px",
                "vertical_peak_fraction",
                "vertical_peak_strength",
                "vertical_stability",
                "vertical_acf_length_px",
                "horizontal_peak_wavelength_px",
                "horizontal_peak_fraction",
                "horizontal_peak_strength",
                "horizontal_stability",
                "horizontal_acf_length_px",
            ]
        ]
        .median()
        .reset_index()
    )
    directional_summary.to_csv(args.out_dir / "directional_summary.csv", index=False)
    _make_figures(metrics, directional, args.out_dir)
    print(summary.to_string(index=False), flush=True)
    print("saved", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
