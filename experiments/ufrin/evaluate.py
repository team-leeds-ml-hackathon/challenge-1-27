"""Evaluate U-FRIN with the team's local self-supervised metrics and calibration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trustfill.calibration.calibrate import predict_samples, scales_from_predictions
from trustfill.interface import Sample
from trustfill.local_scoring import (
    score_rows,
    summarise,
    two_fold_calibrated_rows,
)

from .predict import UFRINPredictor, load_predictor


def _summary_frame(rows: Sequence[dict[str, Any]], label: str) -> pd.DataFrame:
    frame = summarise(list(rows)).reset_index()
    frame.insert(0, "calibration", label)
    return frame


def _datasets(samples: Sequence[Sample]) -> list[str]:
    return sorted({sample.info.dataset for sample in samples})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate_target_self_supervised(
    run_dir: str | Path,
    samples: Sequence[Sample],
    *,
    device: str | None = "auto",
    out_dir: str | Path | None = None,
    method_name: str = "ufrin",
) -> dict[str, Any]:
    """Score target self-supervised samples, calibrate, and save the results.

    This function is for the target AFM images only after the model's clean
    external validation is complete. The samples themselves come from the
    approved ``trustfill`` self-supervised protocol; no hidden ground truth is
    used.
    """

    if not samples:
        raise ValueError("At least one target sample is required")
    root = Path(out_dir) if out_dir is not None else Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    predictor = load_predictor(run_dir, device=device)
    predictions = predict_samples(predictor, list(samples), method_name=method_name)

    raw_rows = score_rows(list(samples), predictions)
    two_fold_rows = two_fold_calibrated_rows(list(samples), predictions)
    raw_frame = _summary_frame(raw_rows, "raw")
    two_fold_frame = _summary_frame(two_fold_rows, "two_fold")
    metrics = pd.concat((raw_frame, two_fold_frame), ignore_index=True)
    metrics_path = root / "target_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    raw_rows_path = root / "target_metrics_raw_rows.csv"
    pd.DataFrame(raw_rows).to_csv(raw_rows_path, index=False)
    two_fold_rows_path = root / "target_metrics_two_fold_rows.csv"
    pd.DataFrame(two_fold_rows).to_csv(two_fold_rows_path, index=False)

    scale_per_kind, n_pixels_per_kind = scales_from_predictions(list(samples), predictions)
    calibration_path = root / "target_calibration.json"
    _write_json(
        calibration_path,
        {
            "method": method_name,
            "protocol": (
                "target self-supervised; scales are fitted on all target samples for "
                "deployment, while target_metrics.csv reports raw and two-fold calibrated "
                "scores separately"
            ),
            "datasets": _datasets(samples),
            "n_samples": len(samples),
            "scale_per_kind": scale_per_kind,
            "n_pixels_per_kind": n_pixels_per_kind,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checkpoint": str((Path(run_dir) / "best.pt").resolve()),
        },
    )
    return {
        "metrics_csv": str(metrics_path),
        "raw_rows_csv": str(raw_rows_path),
        "two_fold_rows_csv": str(two_fold_rows_path),
        "calibration_json": str(calibration_path),
        "scale_per_kind": scale_per_kind,
        "n_pixels_per_kind": n_pixels_per_kind,
        "n_samples": len(samples),
        "datasets": _datasets(samples),
    }


def evaluate_external_validation(
    run_dir: str | Path,
    samples: Sequence[Sample],
    *,
    device: str | None = "auto",
    out_dir: str | Path | None = None,
    method_name: str = "ufrin",
) -> dict[str, Any]:
    """Score the fixed external held-out samples without target calibration."""

    if not samples:
        raise ValueError("At least one external sample is required")
    root = Path(out_dir) if out_dir is not None else Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    predictor: UFRINPredictor = load_predictor(run_dir, device=device)
    predictions = predict_samples(predictor, list(samples), method_name=method_name)
    rows = score_rows(list(samples), predictions)
    metrics_path = root / "external_metrics.csv"
    _summary_frame(rows, "raw").to_csv(metrics_path, index=False)
    rows_path = root / "external_metrics_rows.csv"
    pd.DataFrame(rows).to_csv(rows_path, index=False)
    return {
        "metrics_csv": str(metrics_path),
        "rows_csv": str(rows_path),
        "n_samples": len(samples),
        "datasets": _datasets(samples),
    }
