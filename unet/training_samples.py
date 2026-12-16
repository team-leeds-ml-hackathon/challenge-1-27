"""
training_samples.py: turns the training images into UNet training samples.

    from training_samples import load_frames, make_sample
    frames = load_frames()                       # every training image x 4 flips
    rng = np.random.default_rng(0)
    sample = make_sample(frames[0], rng)         # one 256 x 256 training sample

Steps, in order:
1. load_frames: every training image (real 'train' scans + challenge images),
   each in 4 versions: original, mirrored left-right, mirrored top-bottom and
   rotated 180 degrees. All 4 keep the scan rows horizontal, as in the test
   images. The frames are made once and every one is used.
2. make_sample, called anew for each frame every epoch:
   a. random 256 x 256 crop (the challenge images are already 256 x 256, so
      their 'crop' is the whole image)
   b. normalise to 0-1 from the known pixels of the crop
   c. hide pixels with a random mask of a random type (masks.py)
   d. biharmonic pre-fill of every missing pixel (utils.biharmonic_fill)
The UNet then gets the pre-filled image and predicts a correction to it.

Challenge images are used for training only: their real gaps (NaN) plus one
new training mask. Validation is on the real 'val' scans. (Setting
CONFIG["hide_reserved"] to True would also hide split.py's reserved pixels.)
"""

import numpy as np

from data import load_data
from masks import make_mask
from split import load_split
from utils import biharmonic_fill


CONFIG = {
    "crop_size": 256,                           # same as the challenge images
    "flips": ["original", "mirror_lr", "mirror_ud", "rotate_180"],
    "exclude_sources": ["luna_afmlevel", "luna_rajan2025_tise2"],   # left out for now
    "hide_reserved": False,                     # False: challenge images are training only, validation
                                                # is on the real val scans; True hides split.py's reserved pixels
}


# ---------------------------------------------------------------------------
# Building the frames: every training image in 4 orientations
# ---------------------------------------------------------------------------

def flip(image, name):
    """One of the 4 flips that keep the rows as rows (image[row, column])."""
    if name == "original":
        return image
    if name == "mirror_lr":
        return image[:, ::-1]          # columns reversed
    if name == "mirror_ud":
        return image[::-1, :]          # rows reversed
    if name == "rotate_180":
        return image[::-1, ::-1]       # both, the same as a 180 degree turn
    raise ValueError(f"unknown flip {name!r}; choose from {CONFIG['flips']}")


def load_frames(split_name="train"):
    """
    Every image of one split ('train' or 'val'); training images in all 4 flips.
    Real scans: whole scans from split.py, without the excluded sources.
    Challenge images: all of them (only for 'train'), with their gaps and,
    if CONFIG["hide_reserved"], their reserved pixels set to NaN.
    Returns a list of dicts: {"image" (NaN = unknown), "id", "source", "flip"}.
    """
    real, real_manifest, challenge = load_data()
    split, reserved = load_split()

    # Start from one unflipped copy of each image, then add the flips
    images = []
    for scan_id, details in split["real_scans"].items():
        source = real_manifest[scan_id]["source"]
        if details["split"] == split_name and source not in CONFIG["exclude_sources"]:
            images.append({"image": real[scan_id], "id": scan_id, "source": source})

    if split_name == "train":
        for i, image_id in enumerate(challenge["ids"]):
            image = challenge["masked"][i].astype(np.float32)     # NaN in the gaps
            if CONFIG["hide_reserved"]:
                image = np.where(reserved[image_id], np.nan, image)
            images.append({"image": image, "id": image_id, "source": "challenge"})

    # Flips only for training: validation stays fixed so its score is comparable
    flips = CONFIG["flips"] if split_name == "train" else ["original"]
    frames = []
    for item in images:
        for name in flips:
            # .copy() so every frame is its own plain array, not a view
            frames.append({**item, "image": flip(item["image"], name).copy(), "flip": name})
    return frames


# ---------------------------------------------------------------------------
# One training sample: crop, normalise, mask, pre-fill
# ---------------------------------------------------------------------------

def random_crop(image, size, rng):
    """A random size x size window; an image of exactly that size is returned whole."""
    n_rows, n_cols = image.shape
    top = rng.integers(n_rows - size + 1)      # 0 when the image is already that size
    left = rng.integers(n_cols - size + 1)
    return image[top:top + size, left:left + size]


def normalise(image):
    """
    Scale to 0-1 from the known (non-NaN) pixels:
        x = (z - lo) / (hi - lo)
    with lo, hi the lowest and highest known pixel, so the known pixels run
    from exactly 0 to 1. Returns (x, lo, hi); undo it with denormalise.
    """
    lo, hi = np.nanmin(image), np.nanmax(image)
    scale = hi - lo if hi > lo else 1.0        # a perfectly flat crop: just shift it
    return (image - lo) / scale, float(lo), float(lo + scale)


def denormalise(x, lo, hi):
    """Back to the original units: z = lo + x (hi - lo). For a std, use std * (hi - lo)."""
    return lo + x * (hi - lo)


def make_sample(frame, rng, mask_kind="random"):
    """
    One training sample from one frame, with a new crop and mask each call.
    mask_kind: one of masks.MASK_KINDS, or "random" for a random type.
    Returns a dict:
        input     : biharmonic pre-filled normalised image (no NaN), what the
                    UNet sees; it predicts a correction: mean = input + delta
        mask      : bool, True = missing in the input (new holes + gaps already there)
        target    : normalised true image, NaN where the truth is unknown
        loss_mask : bool, True = pixels to train on (newly hidden and known)
        lo, hi    : normalisation, to get back to the original units
        id, source, flip, mask_kind, mask_seed : where the sample came from
    """
    # a. crop, b. normalise from the known pixels
    crop = random_crop(frame["image"], CONFIG["crop_size"], rng)
    target, lo, hi = normalise(crop)
    known = np.isfinite(target)

    # c. new holes of a random type, on top of any gaps already there
    seed = int(rng.integers(2**31))
    new_holes, kind, seed = make_mask(mask_kind, target.shape, seed)
    mask = new_holes | ~known

    # d. biharmonic pre-fill of every missing pixel
    masked = np.where(mask, np.nan, target)
    prefill = biharmonic_fill(masked, mask).astype(np.float32)

    return {
        "input": prefill,
        "mask": mask,
        "target": target.astype(np.float32),
        "loss_mask": new_holes & known,
        "lo": lo, "hi": hi,
        "id": frame["id"], "source": frame["source"], "flip": frame["flip"],
        "mask_kind": kind, "mask_seed": seed,
    }
