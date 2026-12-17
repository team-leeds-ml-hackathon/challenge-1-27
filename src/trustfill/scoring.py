"""Helpers for official Challenge 1.27 scoring and result recording.

UQ means uncertainty quantification. Official result rows are keyed by the
dataset, reconstruction method, UQ method, and mask group.

All contact with the scoring server goes through the organisers' client in
``trustfill._vendor.scoring_client``. ``download_dataset`` and
``score_official`` call it with the repository's ``data/`` folder, so the
result does not depend on the current working directory.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx  # installed with gradio_client; the scoring client's network errors are httpx errors
import numpy as np
import pandas as pd

from ._vendor import scoring_client as ch
from .data import DATA_DIR, REPO_ROOT

# The scoring client's network library waits only 5 s for each step of an
# upload, which a slow or busy connection can exceed. Give it longer, and try
# a failed request again a couple of times.
NETWORK_TIMEOUT_S = 120
RETRY_WAITS_S = [30, 60]  # seconds to wait before each new try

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


def _use_longer_timeout() -> None:
    """Give the scoring client's connection a longer network timeout.

    The organisers' client (not edited) makes its connection on first use, and
    passes ``httpx_kwargs`` on to every upload and download.
    """

    ch._server().httpx_kwargs.setdefault("timeout", NETWORK_TIMEOUT_S)


def download_dataset(dataset: str) -> None:
    """Download one masked dataset into data/ (skipped if already there)."""

    # Only connect when the file is missing, so offline work still runs.
    if not (DATA_DIR / f"{dataset}.npz").exists():
        _use_longer_timeout()
    ch.get_data(dataset, data_dir=str(DATA_DIR))


def score_official(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    dataset: str,
    *,
    maps_per_group: int,
) -> dict[str, Any]:
    """Send one prediction set to the official scoring server and return its result.

    maps_per_group: error-map rows per mask type, 0-3 (0 = metrics only).

    The scores are not printed; the caller saves them. Error maps, if asked
    for, are shown in the notebook and returned in the result. They contain
    ground truth: look at them, but never use them for training or tuning.
    """

    _use_longer_timeout()
    for wait in RETRY_WAITS_S:
        try:
            return _check(predictions, dataset, maps_per_group)
        except httpx.TransportError as error:
            # Timeouts and dropped connections. Sending again is safe: there
            # is no limit on scoring requests.
            print(
                f"Scoring request failed ({type(error).__name__}); trying again in {wait} s ...",
                flush=True,
            )
            time.sleep(wait)
    # Last try: if this one fails too, the error is shown.
    return _check(predictions, dataset, maps_per_group)


def _check(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    dataset: str,
    maps_per_group: int,
) -> dict[str, Any]:
    """One scoring request through the organisers' client."""

    # The client only asks the server for maps when show_maps is True.
    return ch.check(
        predictions,
        dataset,
        data_dir=str(DATA_DIR),
        verbose=False,
        show_maps=maps_per_group > 0,
        maps_per_group=maps_per_group,
    )


def git_commit() -> str:
    """Return the current git commit (short hash), or "unknown" if git isn't available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def validate_predictions(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    data: Mapping[str, Mapping[str, np.ndarray]],
    *,
    name: str = "predictions",
) -> None:
    """Check the official payload contract and the team's mean/std storage conventions."""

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
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f"{name}[{sid}]: mean/std must contain only finite values")

        observed = ~mask
        original_visible = np.asarray(sample["masked"])[observed]
        if not np.allclose(mean[observed], original_visible, rtol=1e-6, atol=1e-8):
            raise ValueError(f"{name}[{sid}]: observed mean values must be preserved")
        if (std[mask] < 0).any():
            raise ValueError(f"{name}[{sid}]: std contains negative values")
        if not (std[mask] > 0).all():
            raise ValueError(f"{name}[{sid}]: std must be positive at missing pixels")
        if not (std[observed] == 0).all():
            raise ValueError(f"{name}[{sid}]: std must be zero outside the missing mask")


def prediction_fingerprint(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    data: Mapping[str, Mapping[str, np.ndarray]],
) -> str:
    """Hash exactly the values that the official client sends for scoring."""

    packed = ch.pack_predictions(predictions, data)
    digest = hashlib.sha256()
    for key in sorted(packed):
        values = np.ascontiguousarray(packed[key], dtype="<f4")
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(values.tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def create_run_directory(
    results_dir: str | Path,
    timestamp: str | None = None,
) -> tuple[Path, str]:
    """Create ``results/<timestamp>`` and return the path and label."""

    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(results_dir) / stamp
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
