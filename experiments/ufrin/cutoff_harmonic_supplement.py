"""Supplementary cutoff analysis for the harmonic-fill baseline.

The main reliability analysis found that harmonic fill is much stronger than
B1 at 16/32 px cutoff. This script checks the harmonic-fill complementarity
and its target cutoff behaviour without retraining anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.ufrin.data import (
    TARGET_DATASETS,
    build_external_groups,
    collect_mask_templates,
    load_external_records,
    load_target_self_supervised_samples,
    split_external_records,
)
from experiments.ufrin.directional_benchmark import (
    predict_boundary_row,
    predict_normalized_convolution,
)
from experiments.ufrin.harmonic import harmonic_fill
from experiments.ufrin.predict import load_predictor
from experiments.ufrin.reliability_analysis import (
    _data_range,
    _eval_mask,
    _nrmse_pearson,
    build_external_samples,
)
from trustfill.calibration.calibrate import predict_samples

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _external_cutoff(limit: int | None = None) -> list[Any]:
    records = load_external_records()
    split = split_external_records(records, build_external_groups(records))
    samples = [
        item
        for item in build_external_samples(split.val, split.groups, collect_mask_templates())
        if item.cutoff_depth is not None
    ]
    return samples if limit is None else samples[:limit]


def _target_cutoff(limit: int | None = None) -> list[Any]:
    samples = [
        sample
        for sample in load_target_self_supervised_samples(datasets=TARGET_DATASETS, seed=0)
        if sample.info.mask_kind == "cutoff"
    ]
    return samples if limit is None else samples[:limit]


def _external_rows(
    samples: list[Any],
    predictions: list[Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item, prediction in zip(samples, predictions):
        ufrin = np.asarray(prediction.mean, dtype=float)
        b0 = predict_normalized_convolution(item.sample.masked_image, item.sample.mask)
        b1 = predict_boundary_row(item.sample.masked_image, item.sample.mask)
        harmonic = harmonic_fill(item.sample.masked_image, item.sample.mask)
        truth = np.asarray(item.sample.truth, dtype=float)
        mask = item.sample.mask
        data_range = _data_range(item.sample)
        for method, mean in (("UFRIN", ufrin), ("B0", b0), ("B1", b1), ("Harmonic", harmonic)):
            nrmse, pearson = _nrmse_pearson(truth, mean, mask, data_range)
            rows.append(
                {
                    "corpus": "external",
                    "group": item.group,
                    "image_id": item.sample.info.image_id,
                    "cutoff_depth": item.cutoff_depth,
                    "analysis": "candidate",
                    "method": method,
                    "weight": np.nan,
                    "nrmse": nrmse,
                    "pearson": pearson,
                }
            )
        for other_name, other in (("Harmonic", harmonic), ("B1", b1)):
            for weight in WEIGHTS:
                mean = weight * ufrin + (1.0 - weight) * other
                nrmse, pearson = _nrmse_pearson(truth, mean, mask, data_range)
                rows.append(
                    {
                        "corpus": "external",
                        "group": item.group,
                        "image_id": item.sample.info.image_id,
                        "cutoff_depth": item.cutoff_depth,
                        "analysis": f"UFRIN-{other_name}",
                        "method": other_name,
                        "weight": weight,
                        "nrmse": nrmse,
                        "pearson": pearson,
                    }
                )
    return rows


def _target_rows(samples: list[Any], predictions: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample, prediction in zip(samples, predictions):
        ufrin = np.asarray(prediction.mean, dtype=float)
        b0 = predict_normalized_convolution(sample.masked_image, sample.mask)
        harmonic = harmonic_fill(sample.masked_image, sample.mask)
        truth = np.asarray(sample.truth, dtype=float)
        mask = _eval_mask(sample)
        finite = truth[np.isfinite(truth)]
        data_range = float(finite.max() - finite.min())
        for method, mean in (("UFRIN", ufrin), ("B0", b0), ("Harmonic", harmonic)):
            nrmse, pearson = _nrmse_pearson(truth, mean, mask, data_range)
            rows.append(
                {
                    "corpus": "target",
                    "group": sample.info.dataset,
                    "image_id": sample.info.image_id,
                    "cutoff_depth": "",
                    "analysis": "candidate",
                    "method": method,
                    "weight": np.nan,
                    "nrmse": nrmse,
                    "pearson": pearson,
                }
            )
        for other_name, other in (("Harmonic", harmonic), ("B0", b0)):
            for weight in WEIGHTS:
                mean = weight * ufrin + (1.0 - weight) * other
                nrmse, pearson = _nrmse_pearson(truth, mean, mask, data_range)
                rows.append(
                    {
                        "corpus": "target",
                        "group": sample.info.dataset,
                        "image_id": sample.info.image_id,
                        "cutoff_depth": "",
                        "analysis": f"UFRIN-{other_name}",
                        "method": other_name,
                        "weight": weight,
                        "nrmse": nrmse,
                        "pearson": pearson,
                    }
                )
    return rows


def run(out_dir: str | Path = "results/ufrin/reliability") -> dict[str, Any]:
    external = _external_cutoff()
    target = _target_cutoff()
    predictor = load_predictor("results/ufrin/cpu_seed0", device="cpu")
    external_predictions = predict_samples(
        predictor, [item.sample for item in external], method_name="ufrin"
    )
    target_predictions = predict_samples(predictor, target, method_name="ufrin")
    rows = _external_rows(external, external_predictions) + _target_rows(
        target, target_predictions
    )
    frame = pd.DataFrame(rows)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "cutoff_harmonic_supplement_rows.csv", index=False)
    candidate = frame[frame.analysis == "candidate"]
    candidate.groupby(["corpus", "group", "method", "cutoff_depth"])[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "cutoff_harmonic_candidates.csv", index=False
    )
    fusion = frame[frame.analysis != "candidate"]
    fusion.groupby(["corpus", "analysis", "weight", "cutoff_depth"])[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "cutoff_harmonic_fusion.csv", index=False
    )
    fusion.groupby(["corpus", "group", "analysis", "weight", "cutoff_depth"])[["nrmse", "pearson"]].mean().reset_index().to_csv(
        output / "cutoff_harmonic_fusion_by_group.csv", index=False
    )
    return {
        "external_samples": len(external),
        "target_samples": len(target),
        "rows": len(frame),
    }


if __name__ == "__main__":
    print(run())
