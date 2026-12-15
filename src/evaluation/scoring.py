"""Helpers for official Challenge 1.27 scoring and result recording."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import re

import numpy as np
import pandas as pd

from supplied_materials import scoring_client as ch

OFFICIAL_METRICS = list(ch.METRICS)
SCORE_COLUMNS = [
    "timestamp",
    "dataset",
    "reconstructor",
    "uq",
    "group",
    "n",
    *OFFICIAL_METRICS,
]


def validate_predictions(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    data: Mapping[str, Mapping[str, np.ndarray]],
    *,
    name: str = "predictions",
) -> None:
    """Check the exact payload contract required by the official client."""

    missing = [sid for sid in data if sid not in predictions]
    if missing:
        raise ValueError(
            f"{name}: missing predictions for {len(missing)} image(s), e.g. {missing[:3]}"
        )

    for sid, sample in data.items():
        prediction = predictions[sid]
        if not isinstance(prediction, Mapping) or "mean" not in prediction or "std" not in prediction:
            raise ValueError(f"{name}[{sid}]: expected a mapping with 'mean' and 'std'")

        mask = np.asarray(sample["mask"], dtype=bool)
        mean = np.asarray(prediction["mean"])
        std = np.asarray(prediction["std"])
        if mean.shape != mask.shape or std.shape != mask.shape:
            raise ValueError(f"{name}[{sid}]: mean/std shape must match the image mask")
        if not np.isfinite(mean[mask]).all() or not np.isfinite(std[mask]).all():
            raise ValueError(f"{name}[{sid}]: mean/std must be finite at missing pixels")
        if (std[mask] < 0).any():
            raise ValueError(f"{name}[{sid}]: std contains negative values")


def create_run_directory(
    results_dir: str | Path,
    day: str,
    timestamp: str | None = None,
) -> tuple[Path, str]:
    """Create ``results/<day>/<timestamp>`` and return the path and label."""

    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(results_dir) / day / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, stamp


def flatten_official_result(
    result: Mapping[str, Any],
    *,
    dataset: str,
    reconstructor: str,
    uq: str,
    timestamp: str,
) -> list[dict[str, Any]]:
    """Flatten one official response into overall and per-mask-type CSV rows."""

    if "overall" not in result:
        raise ValueError("official result does not contain an 'overall' section")

    groups: list[tuple[str, Mapping[str, Any]]] = [("overall", result["overall"])]
    groups.extend(sorted((result.get("by_group") or {}).items()))

    rows = []
    for group, metrics in groups:
        row: dict[str, Any] = {
            "timestamp": timestamp,
            "dataset": dataset,
            "reconstructor": reconstructor,
            "uq": uq,
            "group": group,
            "n": metrics.get("n"),
        }
        for metric in OFFICIAL_METRICS:
            row[metric] = metrics.get(metric)
        rows.append(row)
    return rows


def write_scores_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write the combined official score table."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    frame.to_csv(path, index=False)
    return path


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or "run"


def save_official_result(
    result: Mapping[str, Any],
    *,
    run_dir: str | Path,
    dataset: str,
    reconstructor: str,
    uq: str,
    timestamp: str,
) -> Path:
    """Save one official response and its optional error maps under ``run_dir``."""

    run_dir = Path(run_dir)
    method_label = f"{reconstructor}__{uq}"
    safe_label = _safe_name(method_label)
    dataset_dir = run_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)

    metrics_result = {key: value for key, value in result.items() if key != "maps"}
    payload = {
        "timestamp": timestamp,
        "dataset": dataset,
        "reconstructor": reconstructor,
        "uq": uq,
        "result": metrics_result,
    }
    json_path = dataset_dir / f"{safe_label}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    maps = result.get("maps") or []
    if maps:
        ch.save_error_maps(result, folder=str(dataset_dir / "maps" / safe_label))

    return json_path
