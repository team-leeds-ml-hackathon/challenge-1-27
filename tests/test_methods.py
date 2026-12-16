"""Smoke test: every registered method runs on synthetic images and keeps the output contract.

No challenge data is needed. The images are small made-up surfaces, so the test
only checks that methods return sensible arrays, not that they are accurate.
"""

import numpy as np

from trustfill import RECONSTRUCTORS, UQ_METHODS
from trustfill.interface import make_infos
from trustfill.pipeline import pair, run_method

SIZE = 64


def make_image():
    """A smooth made-up surface with a little noise, in arbitrary height units."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    surface = np.sin(6 * x) + 0.5 * np.cos(4 * y) + 2.0 * x * y
    return surface + 0.05 * rng.standard_normal((SIZE, SIZE))


def make_masks():
    """One simple mask per official mask kind. True means missing."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    masks = {}

    scan_lines = np.zeros((SIZE, SIZE), dtype=bool)
    scan_lines[::4, :] = True
    masks["scan_lines"] = scan_lines

    masks["random_lines"] = np.abs(y - x) <= 1  # one thin diagonal streak

    masks["lakes"] = (x - 30) ** 2 + (y - 25) ** 2 < 15**2  # one large hole

    blobs = np.zeros((SIZE, SIZE), dtype=bool)
    for cy, cx in [(10, 10), (40, 15), (20, 50), (50, 45)]:
        blobs |= (x - cx) ** 2 + (y - cy) ** 2 < 3**2
    masks["blobs"] = blobs

    masks["dropped_pixels"] = rng.random((SIZE, SIZE)) < 0.1

    cutoff = np.zeros((SIZE, SIZE), dtype=bool)
    cutoff[48:, :] = True  # the scan stopped three quarters of the way down
    masks["cutoff"] = cutoff

    return masks


def make_dataset():
    """A small synthetic dataset in the same format as trustfill.data.load_dataset.

    One image per mask kind. Returns (image, data, manifest).
    """
    image = make_image()
    data = {}
    manifest = {}
    for mask_kind, mask in make_masks().items():
        image_id = f"synthetic_{mask_kind}"
        data[image_id] = {"masked": np.where(mask, np.nan, image), "mask": mask}
        manifest[image_id] = {"mask_kind": mask_kind, "missing_fraction": float(mask.mean())}
    return image, data, manifest


def check_contract(predictions, image, data, label):
    """Check the output rules on the predictions returned by run_method."""
    for image_id, sample in data.items():
        mask = sample["mask"]
        mean = predictions[image_id]["mean"]
        std = predictions[image_id]["std"]
        where = f"{label} on {image_id}"
        assert mean.shape == image.shape, f"{where}: wrong mean shape"
        assert std.shape == image.shape, f"{where}: wrong std shape"
        assert np.isfinite(mean).all(), f"{where}: mean has NaN or inf"
        assert np.isfinite(std).all(), f"{where}: std has NaN or inf"
        assert np.array_equal(mean[~mask], image[~mask]), f"{where}: observed pixels changed"
        assert (std[mask] > 0).all(), f"{where}: std must be > 0 at missing pixels"
        assert (std[~mask] == 0).all(), f"{where}: std must be 0 at observed pixels"


def test_every_reconstruction_and_uq_pair_keeps_the_output_contract():
    image, data, manifest = make_dataset()
    infos = make_infos("synthetic", manifest)
    assert RECONSTRUCTORS, "no reconstruction methods are registered"
    assert UQ_METHODS, "no UQ methods are registered"

    for reconstructor_name, reconstruct in RECONSTRUCTORS.items():
        for uq_name, estimate_std in UQ_METHODS.items():
            label = f"{reconstructor_name}+{uq_name}"
            predictor = pair(reconstruct, estimate_std)
            predictions = run_method(predictor, data, infos, method_name=label)
            check_contract(predictions, image, data, label)
