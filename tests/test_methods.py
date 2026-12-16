"""Smoke test: every registered method runs on synthetic images and keeps the output contract.

No challenge data is needed. The images are small made-up surfaces, so the test
only checks that methods return sensible arrays, not that they are accurate.
"""

import numpy as np

from trustfill import RECONSTRUCTORS, UQ_METHODS
from trustfill.interface import ImageInfo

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


def test_every_method_keeps_the_output_contract():
    image = make_image()
    assert RECONSTRUCTORS, "no reconstruction methods are registered"
    assert UQ_METHODS, "no UQ methods are registered"

    for mask_kind, mask in make_masks().items():
        masked_image = np.where(mask, np.nan, image)
        info = ImageInfo(
            dataset="synthetic",
            image_id=f"test_{mask_kind}",
            mask_kind=mask_kind,
            missing_fraction=float(mask.mean()),
            seed=0,
        )

        for reconstructor_name, reconstruct in RECONSTRUCTORS.items():
            label = f"{reconstructor_name} on {mask_kind}"
            mean = reconstruct(masked_image, mask, info=info)
            assert mean.shape == image.shape, f"{label}: wrong mean shape"
            assert np.isfinite(mean).all(), f"{label}: mean has NaN or inf"
            assert np.array_equal(mean[~mask], image[~mask]), f"{label}: observed pixels changed"

            for uq_name, estimate_std in UQ_METHODS.items():
                label = f"{reconstructor_name} + {uq_name} on {mask_kind}"
                std = estimate_std(masked_image, mask, mean, info=info)
                assert std.shape == image.shape, f"{label}: wrong std shape"
                assert np.isfinite(std).all(), f"{label}: std has NaN or inf"
                assert (std[mask] > 0).all(), f"{label}: std must be > 0 at missing pixels"
                assert (std[~mask] == 0).all(), f"{label}: std must be 0 at observed pixels"
