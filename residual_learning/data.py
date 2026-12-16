"""
data.py: the main data script for the UNet. Loads every image it trains on.

    from data import load_data, level_plane
    real, real_manifest, challenge = load_data()

Two kinds of data:
1. Real scans: every scan in data/training_data/real_scans.npz (the scans removed
   by hand in build_real_dataset.CONFIG["removed"] are already left out).
   Each is levelled with a first-order 2D polynomial (a plane), see level_plane.
2. Challenge images (the hackathon test set): loaded exactly as downloaded and
   NEVER levelled, so the pixels the server scores are left unchanged.
"""

import numpy as np

from build_real_dataset import load_real_dataset
from utils import load_all, load_manifest


CONFIG = {
    "challenge_dataset": "topography",
}


def level_plane(image):
    """
    Subtract the best-fit plane z = c0 + c1*x + c2*y (least squares), as in
    playNano's remove_plane. x and y run from -1 to 1 across the image, and only
    finite pixels are used in the fit, so NaN gaps stay NaN.
    """
    height, width = image.shape
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    use = np.isfinite(image)
    A = np.stack([np.ones(use.sum()), x[use], y[use]], axis=1)    # one row [1, x, y] per pixel
    c0, c1, c2 = np.linalg.lstsq(A, image[use], rcond=None)[0]
    return image - (c0 + c1 * x + c2 * y)


def load_data():
    """
    Returns (real, real_manifest, challenge):
        real          : dict {scan id: 2D float32 height map in nm, plane-levelled}
        real_manifest : dict {scan id: details (source, file, pixel_nm, ...)}
        challenge     : dict with "ids", "masked" (N, H, W; NaN = missing),
                        "mask" (N, H, W; True = missing), "manifest", all unlevelled
    """
    # Real scans: level every one
    real, real_manifest = load_real_dataset()
    real = {scan_id: level_plane(image).astype(np.float32) for scan_id, image in real.items()}

    # Challenge images: loaded as they are, never levelled (this is the test set)
    dataset = CONFIG["challenge_dataset"]
    ids, masked, mask = load_all(dataset)
    challenge = {"ids": ids, "masked": masked, "mask": mask, "manifest": load_manifest(dataset)}
    return real, real_manifest, challenge
