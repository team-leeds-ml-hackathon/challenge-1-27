"""Local loading and validation of Challenge 1.27 masked datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from supplied_materials import scoring_client as ch

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DATASET_NAMES = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")


def _validate_dataset(
    data: dict[str, dict[str, np.ndarray]],
    manifest: dict[str, dict[str, Any]],
    *,
    dataset: str,
    data_dir: Path,
) -> None:
    if set(data) != set(manifest):
        raise ValueError(
            f"{dataset}: image ids in the NPZ and manifest do not match "
            f"(NPZ={len(data)}, manifest={len(manifest)})"
        )

    for image_id, sample in data.items():
        if "masked" not in sample or "mask" not in sample:
            raise ValueError(f"{image_id}: expected 'masked' and 'mask' arrays")

        masked = np.asarray(sample["masked"])
        mask = np.asarray(sample["mask"])
        if masked.ndim != 2 or masked.shape != mask.shape:
            raise ValueError(f"{image_id}: invalid image/mask shape {masked.shape}/{mask.shape}")
        if mask.dtype != np.bool_:
            raise ValueError(f"{image_id}: mask array must be boolean")
        if not np.isfinite(masked[~mask]).all():
            raise ValueError(f"{image_id}: visible pixels contain non-finite values")
        if not np.isnan(masked[mask]).all():
            raise ValueError(f"{image_id}: missing pixels must be represented by NaN")

        entry = manifest[image_id]
        if "mask_kind" not in entry:
            raise ValueError(f"{image_id}: manifest entry is missing 'mask_kind'")
        if "missing_fraction" not in entry:
            raise ValueError(f"{image_id}: manifest entry is missing 'missing_fraction'")

    if not data:
        raise ValueError(f"{dataset}: dataset in {data_dir} is empty")


def load_dataset(
    dataset: str,
    data_dir: str | Path | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Load one of the fixed challenge datasets from ``data_dir``.

    The official scoring client is used as the single source of truth for the
    on-disk format. This function only reads local files and never downloads
    data implicitly.
    """

    root = Path(data_dir) if data_dir is not None else DATA_DIR
    npz_path = root / f"{dataset}.npz"
    manifest_path = root / f"{dataset}_manifest.json"
    if not npz_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Masked dataset '{dataset}' is not available in {root}. "
            f"Run scoring_client.get_data('{dataset}', data_dir='{root}') first "
            "or copy the downloaded NPZ and manifest into data/."
        )

    data, manifest = ch.load_data(dataset, str(root))
    _validate_dataset(data, manifest, dataset=dataset, data_dir=root)
    return data, manifest


def summarize_dataset(
    data: dict[str, dict[str, np.ndarray]],
    manifest: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return a compact summary used by the integration notebook."""

    shapes = sorted({tuple(int(v) for v in sample["mask"].shape) for sample in data.values()})
    mask_kinds = Counter(str(manifest[sid]["mask_kind"]) for sid in data)
    fractions = [float(manifest[sid]["missing_fraction"]) for sid in data]

    return {
        "n_images": len(data),
        "shapes": shapes,
        "mask_kinds": dict(sorted(mask_kinds.items())),
        "missing_fraction_min": min(fractions) if fractions else None,
        "missing_fraction_max": max(fractions) if fractions else None,
    }
