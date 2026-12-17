"""Reliability-focused analysis for the existing U-FRIN checkpoint.

This module deliberately does no training. It evaluates:

1. U-FRIN / B0 / B1 / harmonic-fill complementarity.
2. Fixed-weight U-FRIN+B0 fusion across mask types and cutoff depths.
3. Model-disagreement correlation with U-FRIN error.
4. Risk-coverage, distance-conditioned calibration and error-ranking metrics.
5. The shallow-cutoff B1/B0 hybrid and its per-image/group stability.

The external images are the 17 complete validation images. The target analysis
uses the official target images with the team's local self-supervised masks;
the official hidden test is never read.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from trustfill.calibration.calibrate import predict_samples, scales_from_predictions
from trustfill.interface import MASK_KINDS, ImageInfo, Sample, image_seed
from trustfill.local_scoring import image_fold

from .data import (
    DEFAULT_EXTERNAL_DIR,
    TARGET_DATASETS,
    build_external_groups,
    collect_mask_templates,
    load_external_records,
    load_target_self_supervised_samples,
    read_external_height,
    split_external_records,
)
from .directional_benchmark import (
    evaluate_prediction,
    predict_boundary_row,
    predict_normalized_convolution,
)
from .hard_masks import make_cutoff_mask
from .harmonic import harmonic_fill
from .predict import load_predictor

CUTOFF_DEPTHS = (16, 32, 64, 77, 96)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DISTANCE_BIN_LABELS = ("1-4", "5-8", "9-16", "17-32", "33-64", "64+")
DISTANCE_BIN_EDGES = (4, 8, 16, 32, 64)
HIGH_ERROR_QUANTILE = 0.9


# ---------------------------------------------------------------------------
# Data structures and sample construction
# ---------------------------------------------------------------------------


@dataclass
class AnalysisSample:
    sample: Sample
    group: str
    dataset: str
    cutoff_depth: int | None = None


@dataclass
class RiskRecord:
    std: np.ndarray
    abs_error: np.ndarray
    distance: np.ndarray
    corpus: str
    calibration: str
    group: str
    dataset: str
    mask_kind: str
    cutoff_depth: int | None
    image_id: str


@dataclass
class DisagreementRecord:
    disagreement: np.ndarray
    ufrin_error: np.ndarray
    other_error: np.ndarray
    corpus: str
    pair: str
    group: str
    dataset: str
    mask_kind: str
    cutoff_depth: int | None
    image_id: str


def _make_sample(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    dataset: str,
    image_id: str,
    mask_kind: str,
    seed: int,
) -> Sample:
    masked = image.astype(np.float64, copy=True)
    masked[mask] = np.nan
    info = ImageInfo(
        dataset=dataset,
        image_id=image_id,
        mask_kind=mask_kind,
        missing_fraction=float(mask.mean()),
        seed=seed,
    )
    return Sample(
        masked_image=masked,
        mask=mask,
        info=info,
        truth=image.astype(np.float64, copy=True),
        eval_mask=mask.copy(),
    )


def build_external_samples(
    val_records: Sequence[Any],
    groups: dict[str, str],
    templates: dict[str, list[np.ndarray]],
    *,
    cutoff_depths: Sequence[int] = CUTOFF_DEPTHS,
) -> list[AnalysisSample]:
    """One fixed mask per kind plus a cutoff-depth sweep."""

    result: list[AnalysisSample] = []
    for record in sorted(val_records, key=lambda item: item.id):
        image = read_external_height(record)
        group = groups[record.parent_id]
        for depth in cutoff_depths:
            mask = make_cutoff_mask(image.shape[0], image.shape[1], int(depth))
            result.append(
                AnalysisSample(
                    _make_sample(
                        image,
                        mask,
                        dataset=record.dataset,
                        image_id=record.id,
                        mask_kind="cutoff",
                        seed=image_seed(0, f"{record.id}::cutoff::{depth}"),
                    ),
                    group=group,
                    dataset=record.dataset,
                    cutoff_depth=int(depth),
                )
            )
        for kind in MASK_KINDS:
            if kind == "cutoff":
                continue
            mask = np.asarray(templates[kind][0], dtype=bool)
            result.append(
                AnalysisSample(
                    _make_sample(
                        image,
                        mask,
                        dataset=record.dataset,
                        image_id=record.id,
                        mask_kind=kind,
                        seed=image_seed(0, f"{record.id}::{kind}"),
                    ),
                    group=group,
                    dataset=record.dataset,
                )
            )
    return result


def build_target_samples() -> list[AnalysisSample]:
    """Target self-supervised samples; the mask is the union seen by U-FRIN."""

    samples = load_target_self_supervised_samples(datasets=TARGET_DATASETS, seed=0)
    return [
        AnalysisSample(
            sample,
            group=sample.info.dataset,
            dataset=sample.info.dataset,
        )
        for sample in samples
    ]


# ---------------------------------------------------------------------------
# Small metric helpers
# ---------------------------------------------------------------------------


def _eval_mask(sample: Sample) -> np.ndarray:
    return np.asarray(sample.eval_mask if sample.eval_mask is not None else sample.mask, dtype=bool)


def _data_range(sample: Sample) -> float:
    truth = np.asarray(sample.truth, dtype=float)
    finite = truth[np.isfinite(truth)]
    if finite.size == 0:
        raise ValueError(f"{sample.info.image_id}: no finite truth")
    value = float(finite.max() - finite.min())
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{sample.info.image_id}: invalid data range")
    return value


def _nrmse_pearson(truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray, data_range: float) -> tuple[float, float]:
    truth_values = truth[mask]
    prediction_values = prediction[mask]
    if truth_values.size == 0:
        raise ValueError("empty evaluation mask")
    nrmse = float(np.sqrt(np.mean((truth_values - prediction_values) ** 2)) / data_range)
    if float(np.std(truth_values)) == 0 or float(np.std(prediction_values)) == 0:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(truth_values, prediction_values)[0, 1])
    return nrmse, pearson


def _fusion_prediction(ufrin_mean: np.ndarray, b0_mean: np.ndarray, weight: float) -> np.ndarray:
    return weight * ufrin_mean + (1.0 - weight) * b0_mean


# ---------------------------------------------------------------------------
# Risk-coverage and ranking metrics
# ---------------------------------------------------------------------------


def _risk_curve(std: np.ndarray, abs_error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(std, kind="stable")
    sorted_error_sq = np.square(abs_error[order])
    cumulative = np.cumsum(sorted_error_sq)
    fractions = np.linspace(0.01, 1.0, 100)
    counts = np.maximum(1, np.ceil(fractions * std.size).astype(np.int64))
    risks = np.sqrt(cumulative[counts - 1] / counts)
    return fractions, risks


def _risk_metrics(std: np.ndarray, abs_error: np.ndarray) -> dict[str, float]:
    if std.size == 0:
        raise ValueError("empty risk array")
    fractions, risks = _risk_curve(std, abs_error)
    aurc = float(np.trapezoid(risks, fractions))
    at_100 = float(np.sqrt(np.mean(np.square(abs_error))))
    at_90 = float(risks[np.argmin(np.abs(fractions - 0.90))])
    at_75 = float(risks[np.argmin(np.abs(fractions - 0.75))])
    at_50 = float(risks[np.argmin(np.abs(fractions - 0.50))])
    threshold = float(np.quantile(abs_error, HIGH_ERROR_QUANTILE))
    high_error = abs_error >= threshold
    if high_error.any() and (~high_error).any():
        auroc = float(roc_auc_score(high_error, std))
    else:
        auroc = float("nan")
    if std.size > 1 and np.std(std) > 0 and np.std(abs_error) > 0:
        spearman = float(spearmanr(std, abs_error).statistic)
        pearson = float(np.corrcoef(std, abs_error)[0, 1])
    else:
        spearman = float("nan")
        pearson = float("nan")
    return {
        "n_pixels": int(std.size),
        "rmse_100": at_100,
        "rmse_90": at_90,
        "rmse_75": at_75,
        "rmse_50": at_50,
        "aurc": aurc,
        "auroc_top10": auroc,
        "spearman": spearman,
        "pearson": pearson,
        "coverage_90": float(np.mean(abs_error <= 1.645 * std)),
    }


def _summary_metrics_for_records(records: Sequence[RiskRecord]) -> dict[str, float]:
    if not records:
        return {}
    std = np.concatenate([record.std for record in records])
    error = np.concatenate([record.abs_error for record in records])
    metrics = _risk_metrics(std, error)
    sample_coverage = []
    sample_corr = []
    for record in records:
        if record.abs_error.size == 0:
            continue
        sample_coverage.append(float(np.mean(record.abs_error <= 1.645 * record.std)))
        if record.std.size > 1 and np.std(record.std) > 0 and np.std(record.abs_error) > 0:
            sample_corr.append(float(np.corrcoef(record.std, record.abs_error)[0, 1]))
    metrics["n_samples"] = len(records)
    metrics["mean_sample_coverage_90"] = float(np.mean(sample_coverage)) if sample_coverage else float("nan")
    metrics["mean_sample_pearson"] = float(np.mean(sample_corr)) if sample_corr else float("nan")
    return metrics


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------


def _subset(records: Sequence[RiskRecord], predicate: Any) -> list[RiskRecord]:
    return [record for record in records if predicate(record)]


def _risk_summary(records: Sequence[RiskRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    corpora = sorted({record.corpus for record in records})
    calibrations = sorted({record.calibration for record in records})
    for corpus in corpora:
        for calibration in calibrations:
            selected = [record for record in records if record.corpus == corpus and record.calibration == calibration]
            if not selected:
                continue
            base = {
                "corpus": corpus,
                "calibration": calibration,
            }
            rows.append(
                {
                    **base,
                    "scope": "overall",
                    "group": "",
                    "mask_kind": "",
                    "cutoff_depth": "",
                    **_summary_metrics_for_records(selected),
                }
            )
            groups = sorted({record.group for record in selected})
            for group in groups:
                rows.append(
                    {
                        **base,
                        "scope": "group",
                        "group": group,
                        "mask_kind": "",
                        "cutoff_depth": "",
                        **_summary_metrics_for_records([r for r in selected if r.group == group]),
                    }
                )
            kinds = sorted({record.mask_kind for record in selected})
            for kind in kinds:
                rows.append(
                    {
                        **base,
                        "scope": "mask_kind",
                        "group": "",
                        "mask_kind": kind,
                        "cutoff_depth": "",
                        **_summary_metrics_for_records([r for r in selected if r.mask_kind == kind]),
                    }
                )
            depths = sorted({record.cutoff_depth for record in selected if record.cutoff_depth is not None})
            for depth in depths:
                rows.append(
                    {
                        **base,
                        "scope": "cutoff_depth",
                        "group": "",
                        "mask_kind": "cutoff",
                        "cutoff_depth": int(depth),
                        **_summary_metrics_for_records([r for r in selected if r.cutoff_depth == depth]),
                    }
                )
    return rows


def _risk_curves(records: Sequence[RiskRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for corpus in sorted({record.corpus for record in records}):
        for calibration in sorted({record.calibration for record in records}):
            selected = [record for record in records if record.corpus == corpus and record.calibration == calibration]
            if not selected:
                continue
            groups = [("overall", "")] + [(record.group, record.group) for record in selected]
            seen: set[str] = set()
            for group, label in groups:
                key = f"{group}::{label}"
                if key in seen:
                    continue
                seen.add(key)
                subset = selected if group == "overall" else [r for r in selected if r.group == group]
                if not subset:
                    continue
                fractions, risks = _risk_curve(
                    np.concatenate([r.std for r in subset]),
                    np.concatenate([r.abs_error for r in subset]),
                )
                for fraction, risk in zip(fractions, risks):
                    rows.append(
                        {
                            "corpus": corpus,
                            "calibration": calibration,
                            "scope": "overall" if group == "overall" else "group",
                            "group": label,
                            "coverage": float(fraction),
                            "risk_rmse": float(risk),
                        }
                    )
    return rows


def _distance_summary(records: Sequence[RiskRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for corpus in sorted({record.corpus for record in records}):
        for calibration in sorted({record.calibration for record in records}):
            selected = [record for record in records if record.corpus == corpus and record.calibration == calibration]
            if not selected:
                continue
            scopes = [("overall", selected)]
            by_group: dict[str, list[RiskRecord]] = defaultdict(list)
            for record in selected:
                by_group[record.group].append(record)
            for group, group_records in by_group.items():
                scopes.append((f"group:{group}", group_records))
            cutoff = [record for record in selected if record.mask_kind == "cutoff"]
            if cutoff:
                scopes.append(("cutoff", cutoff))
                for group, group_records in by_group.items():
                    group_cutoff = [record for record in group_records if record.mask_kind == "cutoff"]
                    if group_cutoff:
                        scopes.append((f"cutoff_group:{group}", group_cutoff))
            for scope, subset in scopes:
                distance = np.concatenate([record.distance for record in subset])
                std = np.concatenate([record.std for record in subset])
                error = np.concatenate([record.abs_error for record in subset])
                if distance.size == 0:
                    continue
                bin_index = np.digitize(distance, DISTANCE_BIN_EDGES, right=True)
                for index, label in enumerate(DISTANCE_BIN_LABELS):
                    in_bin = bin_index == index
                    if not in_bin.any():
                        continue
                    count = int(in_bin.sum())
                    rows.append(
                        {
                            "corpus": corpus,
                            "calibration": calibration,
                            "scope": scope,
                            "distance_bin": label,
                            "n_pixels": count,
                            "rmse": float(np.sqrt(np.mean(np.square(error[in_bin])))),
                            "mean_std": float(np.mean(std[in_bin])),
                            "coverage_90": float(np.mean(error[in_bin] <= 1.645 * std[in_bin])),
                        }
                    )
    return rows


def _disagreement_summary(records: Sequence[DisagreementRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for corpus in sorted({record.corpus for record in records}):
        for pair in sorted({record.pair for record in records}):
            selected = [record for record in records if record.corpus == corpus and record.pair == pair]
            if not selected:
                continue
            scopes: list[tuple[str, str, str, str, Sequence[DisagreementRecord]]] = [
                ("overall", "", "", "", selected)
            ]
            for group in sorted({record.group for record in selected}):
                scopes.append(("group", group, "", "", [r for r in selected if r.group == group]))
            for kind in sorted({record.mask_kind for record in selected}):
                scopes.append(("mask_kind", "", kind, "", [r for r in selected if r.mask_kind == kind]))
            for depth in sorted({record.cutoff_depth for record in selected if record.cutoff_depth is not None}):
                scopes.append(
                    (
                        "cutoff_depth",
                        "",
                        "cutoff",
                        str(int(depth)),
                        [r for r in selected if r.cutoff_depth == depth],
                    )
                )
            for scope, group, kind, depth, subset in scopes:
                d = np.concatenate([r.disagreement for r in subset])
                u_error = np.concatenate([r.ufrin_error for r in subset])
                other_error = np.concatenate([r.other_error for r in subset])
                if d.size < 2:
                    continue
                if np.std(d) > 0 and np.std(u_error) > 0:
                    pearson = float(np.corrcoef(d, u_error)[0, 1])
                    spearman = float(spearmanr(d, u_error).statistic)
                else:
                    pearson = float("nan")
                    spearman = float("nan")
                threshold = float(np.quantile(u_error, HIGH_ERROR_QUANTILE))
                high_error = u_error >= threshold
                auroc = (
                    float(roc_auc_score(high_error, d))
                    if high_error.any() and (~high_error).any()
                    else float("nan")
                )
                if np.std(u_error) > 0 and np.std(other_error) > 0:
                    error_pearson = float(np.corrcoef(u_error, other_error)[0, 1])
                    error_spearman = float(spearmanr(u_error, other_error).statistic)
                else:
                    error_pearson = float("nan")
                    error_spearman = float("nan")
                rows.append(
                    {
                        "corpus": corpus,
                        "pair": pair,
                        "scope": scope,
                        "group": group,
                        "mask_kind": kind,
                        "cutoff_depth": depth,
                        "n_pixels": int(d.size),
                        "disagreement_pearson": pearson,
                        "disagreement_spearman": spearman,
                        "disagreement_auroc_top10": auroc,
                        "error_pearson": error_pearson,
                        "error_spearman": error_spearman,
                    }
                )
    return rows


def _shallow_depth_sweep(
    val_records: Sequence[Any],
    groups: dict[str, str],
    depths: Sequence[int] = (4, 8, 12, 16, 20, 24, 32, 48, 64, 77, 96),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in sorted(val_records, key=lambda item: item.id):
        image = read_external_height(record).astype(float)
        data_range = float(np.nanmax(image) - np.nanmin(image))
        for depth in depths:
            mask = make_cutoff_mask(image.shape[0], image.shape[1], int(depth))
            b0 = predict_normalized_convolution(image, mask)
            b1 = predict_boundary_row(image, mask)
            for method, prediction in (("B0_normconv", b0), ("B1_boundary", b1)):
                metrics = evaluate_prediction(image, prediction, mask)
                rows.append(
                    {
                        "image_id": record.id,
                        "group": groups[record.parent_id],
                        "depth": int(depth),
                        "method": method,
                        "nrmse": metrics["nrmse"],
                        "ssim": metrics["ssim"],
                    }
                )
    return pd.DataFrame(rows)


def _summarize_depth_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for depth, depth_frame in frame.groupby("depth"):
        pivot = depth_frame.pivot(index="image_id", columns="method", values="nrmse")
        b0 = pivot["B0_normconv"]
        b1 = pivot["B1_boundary"]
        base = {
            "depth": int(depth),
            "n_images": int(len(pivot)),
            "B0_mean_nrmse": float(b0.mean()),
            "B1_mean_nrmse": float(b1.mean()),
            "B1_win_rate": float((b1 < b0).mean()),
            "mean_relative_improvement": float(((b0 - b1) / b0).mean()),
            "median_relative_improvement": float(((b0 - b1) / b0).median()),
        }
        rows.append(base)
        for group in sorted(depth_frame.group.unique()):
            group_ids = set(depth_frame.loc[depth_frame.group == group, "image_id"])
            group_pivot = pivot.loc[pivot.index.isin(group_ids)]
            group_b0 = group_pivot["B0_normconv"]
            group_b1 = group_pivot["B1_boundary"]
            rows.append(
                {
                    **base,
                    "depth": int(depth),
                    "group": group,
                    "n_images": int(len(group_pivot)),
                    "B0_mean_nrmse": float(group_b0.mean()),
                    "B1_mean_nrmse": float(group_b1.mean()),
                    "B1_win_rate": float((group_b1 < group_b0).mean()),
                    "mean_relative_improvement": float(((group_b0 - group_b1) / group_b0).mean()),
                    "median_relative_improvement": float(((group_b0 - group_b1) / group_b0).median()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _target_calibration_scales(base_run: Path) -> dict[str, float]:
    payload = json.loads((base_run / "target_calibration.json").read_text(encoding="utf-8"))
    return {kind: float(payload["scale_per_kind"][kind]) for kind in MASK_KINDS}


def _two_fold_scales(
    samples: Sequence[Sample],
    predictions: Sequence[Any],
) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for fold in (0, 1):
        fit_samples = [sample for sample in samples if image_fold(sample.info.image_id) != fold]
        fit_predictions = [prediction for sample, prediction in zip(samples, predictions) if image_fold(sample.info.image_id) != fold]
        scales, _ = scales_from_predictions(fit_samples, fit_predictions)
        result[fold] = scales
    return result


def _fusion_rows(
    sample: AnalysisSample,
    *,
    corpus: str,
    ufrin_mean: np.ndarray,
    b0_mean: np.ndarray,
) -> list[dict[str, Any]]:
    truth = np.asarray(sample.sample.truth, dtype=float)
    mask = _eval_mask(sample.sample)
    data_range = _data_range(sample.sample)
    rows: list[dict[str, Any]] = []
    for weight in WEIGHTS:
        prediction = _fusion_prediction(ufrin_mean, b0_mean, weight)
        nrmse, pearson = _nrmse_pearson(truth, prediction, mask, data_range)
        rows.append(
            {
                "corpus": corpus,
                "group": sample.group,
                "dataset": sample.dataset,
                "image_id": sample.sample.info.image_id,
                "mask_kind": sample.sample.info.mask_kind,
                "cutoff_depth": sample.cutoff_depth if sample.cutoff_depth is not None else "",
                "weight": weight,
                "nrmse": nrmse,
                "pearson": pearson,
            }
        )
    return rows


def _disagreement_records(
    sample: AnalysisSample,
    *,
    corpus: str,
    ufrin_mean: np.ndarray,
    other_mean: np.ndarray,
    pair: str,
) -> DisagreementRecord:
    truth = np.asarray(sample.sample.truth, dtype=float)
    mask = _eval_mask(sample.sample)
    data_range = _data_range(sample.sample)
    return DisagreementRecord(
        disagreement=np.abs(ufrin_mean[mask] - other_mean[mask]) / data_range,
        ufrin_error=np.abs(truth[mask] - ufrin_mean[mask]) / data_range,
        other_error=np.abs(truth[mask] - other_mean[mask]) / data_range,
        corpus=corpus,
        pair=pair,
        group=sample.group,
        dataset=sample.dataset,
        mask_kind=sample.sample.info.mask_kind,
        cutoff_depth=sample.cutoff_depth,
        image_id=sample.sample.info.image_id,
    )


def _risk_record(
    sample: AnalysisSample,
    *,
    corpus: str,
    calibration: str,
    std: np.ndarray,
    ufrin_mean: np.ndarray,
) -> RiskRecord:
    truth = np.asarray(sample.sample.truth, dtype=float)
    mask = _eval_mask(sample.sample)
    data_range = _data_range(sample.sample)
    distance = distance_transform_edt(np.asarray(sample.sample.mask, dtype=bool))
    return RiskRecord(
        std=(std[mask] / data_range).astype(np.float32),
        abs_error=(np.abs(truth[mask] - ufrin_mean[mask]) / data_range).astype(np.float32),
        distance=distance[mask].astype(np.float32),
        corpus=corpus,
        calibration=calibration,
        group=sample.group,
        dataset=sample.dataset,
        mask_kind=sample.sample.info.mask_kind,
        cutoff_depth=sample.cutoff_depth,
        image_id=sample.sample.info.image_id,
    )


def _standard_variants_for_target(
    sample: AnalysisSample,
    raw_std: np.ndarray,
    *,
    two_fold_scales: dict[int, dict[str, float]],
    deployment_scales: dict[str, float],
) -> dict[str, np.ndarray]:
    fold = image_fold(sample.sample.info.image_id)
    kind = sample.sample.info.mask_kind
    return {
        "raw": raw_std,
        "two_fold": raw_std * two_fold_scales[fold][kind],
        "deployment": raw_std * deployment_scales[kind],
    }


def _standard_variants_for_external(
    sample: AnalysisSample,
    raw_std: np.ndarray,
    *,
    target_scales: dict[str, float],
) -> dict[str, np.ndarray]:
    kind = sample.sample.info.mask_kind
    return {
        "raw": raw_std,
        "target": raw_std * target_scales[kind],
    }


def run_analysis(
    *,
    external_dir: str | Path = DEFAULT_EXTERNAL_DIR,
    base_run: str | Path = Path("results") / "ufrin" / "cpu_seed0",
    out_dir: str | Path = Path("results") / "ufrin" / "reliability",
    device: str = "cpu",
) -> dict[str, Any]:
    external_root = Path(external_dir)
    base_root = Path(base_run)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)

    records = load_external_records(external_root)
    groups = build_external_groups(records)
    split = split_external_records(records, groups)
    templates = collect_mask_templates()

    external_samples = build_external_samples(split.val, split.groups, templates)
    target_samples = build_target_samples()

    predictor = load_predictor(base_root, device=device)
    external_predictions = predict_samples(
        predictor,
        [item.sample for item in external_samples],
        method_name="ufrin",
    )
    target_predictions = predict_samples(
        predictor,
        [item.sample for item in target_samples],
        method_name="ufrin",
    )

    target_scales = _target_calibration_scales(base_root)
    two_fold_scales = _two_fold_scales(
        [item.sample for item in target_samples],
        target_predictions,
    )

    fusion_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    disagreement_records: list[DisagreementRecord] = []
    risk_records: list[RiskRecord] = []

    for item, prediction in zip(external_samples, external_predictions):
        ufrin_mean = np.asarray(prediction.mean, dtype=float)
        raw_std = np.asarray(prediction.std, dtype=float)
        b0_mean = predict_normalized_convolution(item.sample.masked_image, item.sample.mask)

        fusion_rows.extend(
            _fusion_rows(
                item,
                corpus="external",
                ufrin_mean=ufrin_mean,
                b0_mean=b0_mean,
            )
        )
        disagreement_records.append(
            _disagreement_records(
                item,
                corpus="external",
                ufrin_mean=ufrin_mean,
                other_mean=b0_mean,
                pair="UFRIN-B0",
            )
        )
        for calibration, std in _standard_variants_for_external(
            item,
            raw_std,
            target_scales=target_scales,
        ).items():
            risk_records.append(
                _risk_record(
                    item,
                    corpus="external",
                    calibration=calibration,
                    std=std,
                    ufrin_mean=ufrin_mean,
                )
            )

        if item.cutoff_depth is not None:
            b1_mean = predict_boundary_row(item.sample.masked_image, item.sample.mask)
            harmonic_mean = harmonic_fill(item.sample.masked_image, item.sample.mask)
            for method, mean in (
                ("UFRIN", ufrin_mean),
                ("B0_normconv", b0_mean),
                ("B1_boundary", b1_mean),
                ("Harmonic", harmonic_mean),
            ):
                metrics = evaluate_prediction(
                    np.asarray(item.sample.truth, dtype=float),
                    mean,
                    item.sample.mask,
                )
                candidate_rows.append(
                    {
                        "corpus": "external",
                        "group": item.group,
                        "image_id": item.sample.info.image_id,
                        "cutoff_depth": item.cutoff_depth,
                        "method": method,
                        **metrics,
                    }
                )
            disagreement_records.append(
                _disagreement_records(
                    item,
                    corpus="external",
                    ufrin_mean=ufrin_mean,
                    other_mean=b1_mean,
                    pair="UFRIN-B1",
                )
            )
            disagreement_records.append(
                _disagreement_records(
                    item,
                    corpus="external",
                    ufrin_mean=ufrin_mean,
                    other_mean=harmonic_mean,
                    pair="UFRIN-Harmonic",
                )
            )

    for item, prediction in zip(target_samples, target_predictions):
        ufrin_mean = np.asarray(prediction.mean, dtype=float)
        raw_std = np.asarray(prediction.std, dtype=float)
        b0_mean = predict_normalized_convolution(item.sample.masked_image, item.sample.mask)
        fusion_rows.extend(
            _fusion_rows(
                item,
                corpus="target",
                ufrin_mean=ufrin_mean,
                b0_mean=b0_mean,
            )
        )
        disagreement_records.append(
            _disagreement_records(
                item,
                corpus="target",
                ufrin_mean=ufrin_mean,
                other_mean=b0_mean,
                pair="UFRIN-B0",
            )
        )
        for calibration, std in _standard_variants_for_target(
            item,
            raw_std,
            two_fold_scales=two_fold_scales,
            deployment_scales=target_scales,
        ).items():
            risk_records.append(
                _risk_record(
                    item,
                    corpus="target",
                    calibration=calibration,
                    std=std,
                    ufrin_mean=ufrin_mean,
                )
            )

    fusion_frame = pd.DataFrame(fusion_rows)
    fusion_frame.to_csv(output / "fusion_rows.csv", index=False)
    external_fusion = fusion_frame[fusion_frame.corpus == "external"]
    target_fusion = fusion_frame[fusion_frame.corpus == "target"]
    external_fusion[external_fusion.mask_kind != "cutoff"].groupby(
        ["mask_kind", "weight"]
    )[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "external_fusion_by_mask_kind.csv", index=False
    )
    external_fusion[external_fusion.mask_kind == "cutoff"].groupby(
        ["cutoff_depth", "weight"]
    )[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "external_fusion_by_cutoff_depth.csv", index=False
    )
    external_fusion.groupby(
        ["group", "mask_kind", "weight"]
    )[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "external_fusion_by_group.csv", index=False
    )
    target_fusion.groupby(
        ["mask_kind", "weight"]
    )[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "target_fusion_by_mask_kind.csv", index=False
    )
    target_fusion.groupby(
        ["group", "mask_kind", "weight"]
    )[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "target_fusion_by_dataset.csv", index=False
    )

    candidate_frame = pd.DataFrame(candidate_rows)
    candidate_frame.to_csv(output / "cutoff_candidate_external.csv", index=False)

    disagreement_frame = pd.DataFrame(_disagreement_summary(disagreement_records))
    disagreement_frame.to_csv(output / "disagreement_summary.csv", index=False)

    risk_summary = pd.DataFrame(_risk_summary(risk_records))
    risk_summary.to_csv(output / "risk_summary.csv", index=False)
    risk_curves = pd.DataFrame(_risk_curves(risk_records))
    risk_curves.to_csv(output / "risk_curves.csv", index=False)
    distance_summary = pd.DataFrame(_distance_summary(risk_records))
    distance_summary.to_csv(output / "distance_calibration.csv", index=False)

    depth_frame = _shallow_depth_sweep(split.val, split.groups)
    depth_frame.to_csv(output / "shallow_cutoff_by_image.csv", index=False)
    depth_summary = _summarize_depth_sweep(depth_frame)
    depth_summary.to_csv(output / "shallow_cutoff_summary.csv", index=False)

    return {
        "out_dir": str(output),
        "n_external_samples": len(external_samples),
        "n_target_samples": len(target_samples),
        "fusion_rows": len(fusion_rows),
        "risk_records": len(risk_records),
        "target_scales": target_scales,
        "two_fold_target_scales": {
            str(fold): scales for fold, scales in two_fold_scales.items()
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="U-FRIN reliability and complementarity analysis.")
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--base-run", type=Path, default=Path("results") / "ufrin" / "cpu_seed0")
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "ufrin" / "reliability")
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    summary = run_analysis(
        external_dir=args.external_dir,
        base_run=args.base_run,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
