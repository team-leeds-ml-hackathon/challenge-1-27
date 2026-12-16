"""Make self-supervised samples: hide extra visible pixels so we know the answer.

The true values inside the challenge's holes are only on the scoring server.
To check a method ourselves, we hide some pixels that *are* visible, run the
method, and compare its fill with the values we hid. These samples are used
for calibration and for the local score.

For each image ("target") and each mask kind:

1. Pick one official mask of that kind from another image of the same dataset
   as a shape template.
2. Try the template in a few orientations and keep the one that hides the most
   visible pixels of the target.
3. The sample's mask is the target's own mask plus the artificial one. Its
   masked image is NaN on all of these pixels, so a method can't see the
   values it has to predict.
4. Only the artificial pixels are compared (``eval_mask``); the target's own
   missing pixels never are, because we don't know their true values.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..interface import ImageInfo, Sample, image_seed

# A sample is only kept if it has at least this many artificial pixels to
# compare, still leaves enough of the image visible to work with, and doesn't
# hide too much of the image in total.
MIN_RESIDUAL_PIXELS = 128
MAX_UNION_MISSING_FRACTION = 0.80
MIN_OBSERVED_PIXELS = 4096


def orientations(template: np.ndarray, mask_kind: str) -> list[np.ndarray]:
    """The orientations of a template mask to try.

    A cutoff hole is where the scan stopped early, so it must stay at the end
    of the scan (the bottom rows). Flipping it upside down would make a
    different problem, so cutoff templates are only mirrored left-right.
    """

    if mask_kind == "cutoff":
        return [template, np.fliplr(template)]
    return [
        template,
        np.fliplr(template),
        np.flipud(template),
        np.flipud(np.fliplr(template)),
    ]


def make_self_supervised_samples(
    data: dict[str, dict[str, np.ndarray]],
    manifest: dict[str, dict[str, Any]],
    *,
    rng: np.random.Generator,
    seed: int,
) -> tuple[list[Sample], dict[str, Any]]:
    """Make one sample per target image and mask kind, where the thresholds allow.

    data, manifest: one dataset, as returned by trustfill.data.load_dataset.
    rng:            chooses the template for each sample.
    seed:           base seed for each sample's info.seed.

    Returns the samples and a few counts describing them.
    """

    # Official masks of each kind, to use as templates.
    templates_by_kind: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for image_id, sample in data.items():
        kind = str(manifest[image_id]["mask_kind"])
        templates_by_kind[kind].append((image_id, np.asarray(sample["mask"], dtype=bool)))

    samples: list[Sample] = []
    skipped: Counter[str] = Counter()

    for target_id in sorted(data):
        target_mask = np.asarray(data[target_id]["mask"], dtype=bool)
        target_kind = str(manifest[target_id]["mask_kind"])

        for mask_kind in sorted(templates_by_kind):
            # Templates from other images only.
            candidates = [mask for image_id, mask in templates_by_kind[mask_kind] if image_id != target_id]
            if not candidates:
                skipped["no_template"] += 1
                continue
            template = candidates[int(rng.integers(len(candidates)))]

            # A cutoff image already lacks the end of its scan, so an artificial
            # cutoff hole can't be added the right way round. (The template is
            # drawn above anyway, so all other samples stay the same.)
            if mask_kind == "cutoff" and target_kind == "cutoff":
                skipped["cutoff_on_cutoff_image"] += 1
                continue

            artificial_mask = best_orientation(template, mask_kind, target_mask)
            if artificial_mask is None:
                skipped["thresholds"] += 1
                continue

            union_mask = target_mask | artificial_mask
            masked_image = np.asarray(data[target_id]["masked"], dtype=np.float64).copy()
            truth = masked_image.copy()  # NaN at the target's own missing pixels
            masked_image[union_mask] = np.nan

            if float(np.std(masked_image[~union_mask])) <= 0:
                skipped["flat_image"] += 1
                continue

            info = ImageInfo(
                dataset=str(manifest[target_id]["dataset"]),
                image_id=target_id,
                mask_kind=mask_kind,
                missing_fraction=float(union_mask.mean()),
                seed=image_seed(seed, f"{target_id}+{mask_kind}"),
            )
            samples.append(
                Sample(
                    masked_image=masked_image,
                    mask=union_mask,
                    info=info,
                    truth=truth,
                    eval_mask=artificial_mask,  # already limited to visible pixels
                )
            )

    counts_per_kind = Counter(sample.info.mask_kind for sample in samples)
    stats = {
        "n_targets": len(data),
        "n_samples": len(samples),
        "samples_per_kind": dict(sorted(counts_per_kind.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    return samples, stats


def best_orientation(template: np.ndarray, mask_kind: str, target_mask: np.ndarray) -> np.ndarray | None:
    """Return the oriented template (limited to visible pixels) that hides the most pixels.

    Returns None if no orientation passes the thresholds.
    """

    visible = ~target_mask
    best_mask = None
    best_count = 0
    for oriented in orientations(template, mask_kind):
        artificial_mask = oriented & visible
        count = int(artificial_mask.sum())
        union_mask = target_mask | artificial_mask
        if count < MIN_RESIDUAL_PIXELS:
            continue
        if float(union_mask.mean()) > MAX_UNION_MISSING_FRACTION:
            continue
        if int((~union_mask).sum()) < MIN_OBSERVED_PIXELS:
            continue
        if count > best_count:
            best_count = count
            best_mask = artificial_mask
    return best_mask
