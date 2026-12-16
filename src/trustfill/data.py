"""Load and validate the local Challenge 1.27 masked datasets.

Data contract
-------------
The ``data`` mapping returned by :func:`load_dataset` is a dictionary keyed by
image ID. Each entry contains two two-dimensional NumPy arrays:

* ``masked``: the observed image with missing pixels set to NaN. Observed pixels
  must be finite; missing pixels must be NaN.
* ``mask``: a boolean array using the official convention. ``True`` marks a
  missing pixel and ``False`` marks an observed pixel.

The ``manifest`` mapping is also a dictionary keyed by image ID. Every entry
provides ``mask_kind`` and ``missing_fraction`` metadata used by the uncertainty
methods and the dataset summary.

The official scoring client (vendored in ``trustfill._vendor``) is the source of
truth for the on-disk format. This module only reads local NPZ and manifest
files; it does not download anything. The notebook calls
``trustfill.scoring.download_dataset`` when the files are absent, then uses
these functions to validate the downloaded files.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ._vendor import scoring_client as ch

# Repository-relative paths keep the module independent of the current working
# directory. The data/ directory is intentionally ignored by Git.
# This file is src/trustfill/data.py, so the repository root is two levels up.
# That only holds for an editable install (pip install -e .), which is how the
# team installs the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

# Official dataset names in display order. A local directory may contain only a
# subset; the notebook downloads one selected dataset on demand.
DATASET_NAMES = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")


def _validate_dataset(
    data: dict[str, dict[str, np.ndarray]],
    manifest: dict[str, dict[str, Any]],
    *,
    dataset: str,
    data_dir: Path,
) -> None:
    """Validate loaded arrays and manifest entries against the data contract.

    The function validates in-memory objects only. It never fills, rescales, or
    otherwise modifies the image data.
    """

    # The NPZ and manifest must describe exactly the same set of image IDs.
    if set(data) != set(manifest):
        raise ValueError(
            f"{dataset}: image ids in the NPZ and manifest do not match "
            f"(NPZ={len(data)}, manifest={len(manifest)})"
        )

    for image_id, sample in data.items():
        if "masked" not in sample or "mask" not in sample:
            raise ValueError(f"{image_id}: expected 'masked' and 'mask' arrays")

        masked_image = np.asarray(sample["masked"])
        missing_mask = np.asarray(sample["mask"])
        if masked_image.ndim != 2 or masked_image.shape != missing_mask.shape:
            raise ValueError(
                f"{image_id}: invalid image/mask shape "
                f"{masked_image.shape}/{missing_mask.shape}"
            )
        if missing_mask.dtype != np.bool_:
            raise ValueError(f"{image_id}: mask array must be boolean")

        # Visible pixels must be finite; missing pixels are represented by NaN.
        if not np.isfinite(masked_image[~missing_mask]).all():
            raise ValueError(f"{image_id}: visible pixels contain non-finite values")
        if not np.isnan(masked_image[missing_mask]).all():
            raise ValueError(f"{image_id}: missing pixels must be represented by NaN")

        metadata = manifest[image_id]
        if "mask_kind" not in metadata:
            raise ValueError(f"{image_id}: manifest entry is missing 'mask_kind'")
        if "missing_fraction" not in metadata:
            raise ValueError(f"{image_id}: manifest entry is missing 'missing_fraction'")

    if not data:
        raise ValueError(f"{dataset}: dataset in {data_dir} is empty")


def load_dataset(
    dataset: str,
    data_dir: str | Path | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Load one official masked dataset from local files.

    Parameters
    ----------
    dataset:
        Official dataset name, such as ``"topography"``.
    data_dir:
        Directory containing ``<dataset>.npz`` and ``<dataset>_manifest.json``.
        When omitted, the repository's ignored ``data/`` directory is used.

    Returns
    -------
    data:
        A dictionary mapping each image ID to ``{"masked": ..., "mask": ...}``.
    manifest:
        A dictionary mapping each image ID to its manifest metadata.

    Raises
    ------
    FileNotFoundError:
        If either local data file is missing.
    ValueError:
        If the loaded arrays and manifest do not satisfy the data contract.

    Notes
    -----
    This function never downloads data. Run
    ``trustfill.scoring.download_dataset(dataset)`` first when the files are
    absent. The notebook performs that step automatically.
    """

    data_directory = Path(data_dir) if data_dir is not None else DATA_DIR
    npz_path = data_directory / f"{dataset}.npz"
    manifest_path = data_directory / f"{dataset}_manifest.json"
    if not npz_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Masked dataset '{dataset}' is not available in {data_directory}. "
            f"Run trustfill.scoring.download_dataset('{dataset}') first "
            "or copy the downloaded NPZ and manifest into data/."
        )

    # The official client owns the NPZ/manifest format. Validate the returned
    # objects before any downstream method or notebook cell can use them.
    data, manifest = ch.load_data(dataset, str(data_directory))
    _validate_dataset(data, manifest, dataset=dataset, data_dir=data_directory)
    return data, manifest


def summarize_dataset(
    data: dict[str, dict[str, np.ndarray]],
    manifest: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize image count, shapes, mask kinds, and missing fractions.

    The result is intended for the compact dataset overview in the integration
    notebook. All values are derived from already validated local data.
    """

    shapes = sorted(
        {
            tuple(int(size) for size in sample["mask"].shape)
            for sample in data.values()
        }
    )
    mask_kind_counts = Counter(
        str(manifest[image_id]["mask_kind"]) for image_id in data
    )
    missing_fractions = [
        float(manifest[image_id]["missing_fraction"]) for image_id in data
    ]

    return {
        "n_images": len(data),
        "shapes": shapes,
        "mask_kinds": dict(sorted(mask_kind_counts.items())),
        "missing_fraction_min": min(missing_fractions) if missing_fractions else None,
        "missing_fraction_max": max(missing_fractions) if missing_fractions else None,
    }
