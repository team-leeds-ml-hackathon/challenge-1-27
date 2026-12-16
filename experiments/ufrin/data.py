"""External AFM loading, leakage-safe grouping, masks, and evaluation samples.

The training pool contains derived augmentations. The unit of splitting is a
parent acquisition group, never an individual file. Nearby parent groups are
merged when their low-passed height maps are almost the same, which catches
duplicate panels and adjacent movie frames that otherwise leak across splits.

This module deliberately has no torch import. It can be imported in a plain
Python environment for data inspection and plotting.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from trustfill.calibration.samples import make_self_supervised_samples
from trustfill.data import DATA_DIR, load_dataset
from trustfill.interface import MASK_KINDS, ImageInfo, Sample, image_seed

TARGET_DATASETS = ("afm_height", "topography")
DEFAULT_EXTERNAL_DIR = DATA_DIR / "Waals epitaxy of 2D materials&afmlevel dataset"
MASK_INDEX = {kind: index for index, kind in enumerate(MASK_KINDS)}

# These parent ids select the approved validation groups. The two Rajan ids
# are merged into one group by their near-identical images. The afMLevel id
# selects its contiguous acquisition run.
VAL_ANCHOR_PARENTS = (
    "train_levelled_1042",
    "Rajan2025__Main__Fig1__1c__TiSe2_60min",
    "Rajan2025__Main__Fig2__2a__TiSe2_He_10sec",
)

# Groups that are so similar that only one of them may be used in a split.
NEAR_DUPLICATE_THRESHOLD = 0.95


@dataclass(frozen=True)
class ExternalRecord:
    """One file in the prepared external AFM pool."""

    id: str
    parent_id: str
    dataset: str
    role: str
    path: Path

    @property
    def is_base(self) -> bool:
        return self.role == "base"


@dataclass
class ExternalSplit:
    """Records selected for training and fixed external validation."""

    train: list[ExternalRecord]
    val: list[ExternalRecord]
    val_groups: tuple[str, ...]
    groups: dict[str, str]


def load_external_records(external_dir: str | Path = DEFAULT_EXTERNAL_DIR) -> list[ExternalRecord]:
    """Load the prepared external AFM manifest and keep only files that exist.

    The manifest is a list of records whose ``npz`` field is relative to the
    dataset's ``npz/`` directory. Missing files are skipped, because the
    prepared pool currently has one base record without a file.
    """

    root = Path(external_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"External AFM manifest not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{manifest_path}: expected a list of records")

    records: list[ExternalRecord] = []
    seen: set[str] = set()
    for entry in payload:
        if not isinstance(entry, Mapping):
            raise ValueError(f"{manifest_path}: each record must be an object")
        name = entry.get("npz")
        if not name:
            continue
        path = root / "npz" / Path(str(name)).name
        if not path.is_file():
            continue
        image_id = str(entry["id"])
        if image_id in seen:
            raise ValueError(f"{manifest_path}: duplicate image id {image_id!r}")
        seen.add(image_id)
        records.append(
            ExternalRecord(
                id=image_id,
                parent_id=str(entry["parent_id"]),
                dataset=str(entry["dataset"]),
                role=str(entry.get("role", "base")),
                path=path,
            )
        )

    if not records:
        raise ValueError(f"No usable external AFM files found under {root}")
    return sorted(records, key=lambda record: record.id)


def read_external_height(record: ExternalRecord) -> np.ndarray:
    """Read one external height map as a finite 2-D float32 array."""

    with np.load(record.path, allow_pickle=False) as archive:
        if "height_nm" not in archive.files:
            raise ValueError(f"{record.path}: missing 'height_nm'")
        image = np.asarray(archive["height_nm"], dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"{record.path}: expected a 2-D height map, got {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError(f"{record.path}: external training images must be finite")
    return image


def initial_group_labels(records: Sequence[ExternalRecord]) -> dict[str, str]:
    """Group parents by acquisition run (afMLevel) or experiment panel (Rajan).

    afMLevel samples are selected from contiguous frame ids. Treating a
    contiguous run as one acquisition prevents adjacent movie frames from
    landing on different sides of a split. Rajan parents have a trailing
    condition token; dropping that token groups repeated scans of the same
    field of view.
    """

    labels: dict[str, str] = {}

    # afMLevel contiguous id runs.
    afm_numbers: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for record in records:
        if record.dataset != "afMLevel":
            continue
        match = re.search(r"(\d+)$", record.parent_id)
        if match is None:
            labels[record.parent_id] = f"afMLevel/{record.parent_id}"
            continue
        afm_numbers[record.parent_id[: match.start()]].append(
            (int(match.group(1)), record.parent_id)
        )
    for _prefix, items in afm_numbers.items():
        numbers = sorted(set(items))
        runs: list[list[int]] = []
        for number, _parent in numbers:
            if runs and number == runs[-1][-1] + 1:
                runs[-1].append(number)
            else:
                runs.append([number])
        for run in runs:
            label = f"afMLevel/run/{run[0]:04d}-{run[-1]:04d}"
            for number, parent in numbers:
                if number in run:
                    labels[parent] = label

    for record in records:
        if record.dataset == "Rajan2025-TiSe2":
            labels[record.parent_id] = record.parent_id.rsplit("__", 1)[0]
        elif record.dataset not in {"afMLevel", "Rajan2025-TiSe2"}:
            labels[record.parent_id] = f"{record.dataset}/{record.parent_id}"

    return labels


def _signature(image: np.ndarray) -> np.ndarray | None:
    """Low-pass, decimate and standardise an image for near-duplicate tests."""

    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) == 0:
        return None
    size = min(array.shape)
    sigma = max(1.0, size / 64.0)
    step = max(1, size // 32)
    low = gaussian_filter(array, sigma=sigma)
    vector = low[::step, ::step].ravel()
    spread = float(vector.std())
    if not np.isfinite(spread) or spread <= 1e-12:
        return None
    return (vector - float(vector.mean())) / spread


def near_duplicate_groups(
    group_images: Mapping[str, Sequence[np.ndarray]],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> dict[str, str]:
    """Merge groups when any pair of their images is almost identical.

    Correlation is computed on low-passed, standardised images. The function
    returns one label per input group; groups that merge share the same label.
    Empty groups and constant images cannot be compared, so they stay alone.
    """

    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    groups = list(group_images)
    parent = {group: group for group in groups}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    def union(first: str, second: str) -> None:
        one, two = find(first), find(second)
        if one != two:
            parent[max(one, two)] = min(one, two)

    vectors: dict[str, np.ndarray] = {}
    for group in groups:
        signatures = [
            signature
            for image in group_images[group]
            if (signature := _signature(image)) is not None
        ]
        if signatures:
            vectors[group] = np.stack(signatures)

    for index, first in enumerate(groups):
        if first not in vectors:
            continue
        for second in groups[index + 1 :]:
            if second not in vectors:
                continue
            similarity = float(np.max(vectors[first] @ vectors[second].T) / vectors[first].shape[1])
            if similarity >= threshold:
                union(first, second)

    components: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        components[find(group)].append(group)

    labels: dict[str, str] = {}
    for members in components.values():
        members.sort()
        label = " + ".join(members) if len(members) > 1 else members[0]
        for group in members:
            labels[group] = label
    return labels


def build_external_groups(
    records: Sequence[ExternalRecord],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> dict[str, str]:
    """Return parent-id -> final acquisition group, with near duplicates merged."""

    initial = initial_group_labels(records)
    group_images: dict[str, list[np.ndarray]] = defaultdict(list)
    for record in records:
        if record.role != "base" or not record.path.is_file():
            continue
        group_images[initial[record.parent_id]].append(read_external_height(record))

    merged = near_duplicate_groups(group_images, threshold=threshold)
    return {
        parent: merged.get(group, group) for parent, group in initial.items()
    }


def split_external_records(
    records: Sequence[ExternalRecord],
    groups: Mapping[str, str],
    *,
    val_anchors: Sequence[str] = VAL_ANCHOR_PARENTS,
) -> ExternalSplit:
    """Split records by group, keeping all augmentations with their parent.

    Validation contains only unflipped/base images. Augmentations whose group
    is in validation are excluded from both sides, because they must not leak
    into training and validation uses only base maps.
    """

    missing = [parent for parent in val_anchors if parent not in groups]
    if missing:
        raise KeyError(f"Validation anchor parent(s) not in groups: {missing}")

    val_groups = tuple(sorted({groups[parent] for parent in val_anchors}))
    train = [record for record in records if groups[record.parent_id] not in val_groups]
    val = [
        record
        for record in records
        if groups[record.parent_id] in val_groups and record.role == "base"
    ]
    if not val:
        raise ValueError("The validation anchors selected no base images.")
    return ExternalSplit(train=train, val=val, val_groups=val_groups, groups=dict(groups))


def mask_templates_from_loaded(
    loaded: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, list[np.ndarray]]:
    """Collect one mask per unique official mask shape, grouped by mask kind."""

    templates: dict[str, list[np.ndarray]] = {kind: [] for kind in MASK_KINDS}
    seen: dict[str, set[str]] = {kind: set() for kind in MASK_KINDS}

    for _dataset, (data, manifest) in loaded.items():
        for image_id in sorted(data):
            kind = str(manifest[image_id]["mask_kind"])
            if kind not in templates:
                raise ValueError(f"{image_id}: unknown mask kind {kind!r}")
            mask = np.asarray(data[image_id]["mask"], dtype=bool)
            digest = hashlib.sha1(np.ascontiguousarray(mask).tobytes()).hexdigest()
            if digest in seen[kind]:
                continue
            seen[kind].add(digest)
            templates[kind].append(mask.copy())
    return templates


def collect_mask_templates(
    data_dir: str | Path | None = None,
    datasets: Sequence[str] = TARGET_DATASETS,
) -> dict[str, list[np.ndarray]]:
    """Load official AFM masks from ``data_dir`` and return unique templates."""

    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    loaded: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    for dataset in datasets:
        loaded[dataset] = load_dataset(dataset, data_dir=directory)
    templates = mask_templates_from_loaded(loaded)
    empty = [kind for kind, masks in templates.items() if not masks]
    if empty:
        raise ValueError(f"No official mask templates found for kind(s): {empty}")
    return templates


def augment_mask(mask: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Apply random flips that keep a cutoff hole at the bottom of the scan.

    A cutoff mask is where the scan stopped, so it may be mirrored left-right
    but never flipped vertically. Other masks are free to use both flips.
    """

    result = np.array(mask, dtype=bool, copy=True)
    if rng.random() < 0.5:
        result = np.fliplr(result)
    if kind != "cutoff" and rng.random() < 0.5:
        result = np.flipud(result)
    return np.ascontiguousarray(result)


def pick_mask(
    templates: Mapping[str, Sequence[np.ndarray]],
    kind: str,
    rng: np.random.Generator,
    *,
    augment: bool = True,
) -> np.ndarray:
    """Choose one mask template of ``kind`` and optionally flip it."""

    choices = templates.get(kind, ())
    if not choices:
        raise ValueError(f"No mask templates for kind {kind!r}")
    mask = np.asarray(choices[int(rng.integers(len(choices)))], dtype=bool)
    return augment_mask(mask, kind, rng) if augment else mask.copy()


def make_external_eval_samples(
    val_records: Sequence[ExternalRecord],
    templates: Mapping[str, Sequence[np.ndarray]],
) -> list[Sample]:
    """Build fixed external validation samples: one base image x one mask per kind."""

    samples: list[Sample] = []
    for record in sorted(val_records, key=lambda item: item.id):
        if record.role != "base":
            raise ValueError(f"{record.id}: validation records must be base maps")
        image = read_external_height(record)
        for kind in MASK_KINDS:
            choices = templates.get(kind, ())
            if not choices:
                raise ValueError(f"No mask templates for kind {kind!r}")
            mask = np.asarray(choices[0], dtype=bool).copy()
            if mask.shape != image.shape:
                raise ValueError(
                    f"{record.id}: mask {mask.shape} does not match image {image.shape}"
                )
            masked = image.astype(np.float64, copy=True)
            masked[mask] = np.nan
            info = ImageInfo(
                dataset=record.dataset,
                image_id=record.id,
                mask_kind=kind,
                missing_fraction=float(mask.mean()),
                seed=image_seed(0, f"{record.id}::{kind}"),
            )
            samples.append(
                Sample(
                    masked_image=masked,
                    mask=mask,
                    info=info,
                    truth=image.astype(np.float64, copy=True),
                    eval_mask=mask.copy(),
                )
            )
    return samples


def load_target_self_supervised_samples(
    data_dir: str | Path | None = None,
    datasets: Sequence[str] = TARGET_DATASETS,
    seed: int = 0,
) -> list[Sample]:
    """Load official AFM samples with extra visible pixels hidden on purpose."""

    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    for dataset in datasets:
        data, manifest = load_dataset(dataset, data_dir=directory)
        dataset_samples, _ = make_self_supervised_samples(data, manifest, rng=rng, seed=seed)
        samples.extend(dataset_samples)
    return samples


def robust_normalise(
    image: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Normalise by median/MAD using only observed finite pixels.

    Returned arrays keep any NaN values, so the caller can still identify the
    original missing region. The scale is the larger of the MAD-based
    standard deviation and the 5-95 % range scaled for a normal distribution.
    The latter stops real features (not just outliers) from being normalised
    into extreme target values. There are standard-deviation and 1.0 fallbacks
    for flat maps.
    """

    array = np.asarray(image, dtype=np.float64)
    missing = np.asarray(mask, dtype=bool)
    if array.shape != missing.shape:
        raise ValueError(f"image shape {array.shape} does not match mask {missing.shape}")
    observed = array[(~missing) & np.isfinite(array)]
    if observed.size < 2:
        raise ValueError("At least two finite observed pixels are required to normalise")

    centre = float(np.median(observed))
    mad = float(np.median(np.abs(observed - centre)))
    robust_sigma = 1.4826 * mad
    # AFM images can have real features (deep pits, tall islands) covering a
    # substantial minority of pixels. A background-only MAD then collapses and
    # makes the target values enormous. Use a 5-95 % range floor so those
    # features set the scale without letting a few extreme pixels dominate.
    low, high = np.percentile(observed, [5.0, 95.0])
    range_sigma = float(high - low) / 3.289707
    scale = max(robust_sigma, range_sigma)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(observed))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    normalised = (array - centre) / scale
    return normalised, centre, float(scale)
