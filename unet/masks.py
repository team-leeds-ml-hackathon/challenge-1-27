"""
masks.py: make random missing-pixel masks like the challenge's six mask types.

    from masks import apply_mask, make_mask, MASK_KINDS

    masked, mask, seed = apply_mask(image, "lakes")          # new random seed each call
    masked, mask, seed = apply_mask(image, "lakes", seed=7)  # the same mask every time
    masked, mask, seed = apply_mask(image, "random")         # a random mask type

A mask is a bool array, True = missing, as in the challenge files. The seed
that made it is returned, so any mask can be made again exactly.

The settings below copy the challenge 'topography' masks (256 x 256), which
were measured to be:
    scan_lines      exactly half the rows (128), chosen at random
    cutoff          the bottom 30% of rows (77 rows), the same in every image
    dropped_pixels  each pixel missing on its own with probability 0.3
    random_lines    1-px lines: 7-13 full rows, 3-12 full columns, 5-10 angled segments (~8%)
    lakes           4-9 filled ellipses at random angles, semi-axes ~2-33 px (3-8%)
    blobs           ~35-40 filled discs of radius 1-5 px (~2%)
Where a range is given, each mask picks a value in it at random. Ranges are a
little wider than in the challenge so the network sees some variety.
"""

import matplotlib.pyplot as plt
import numpy as np


MASK_KINDS = ["scan_lines", "cutoff", "dropped_pixels", "random_lines", "lakes", "blobs"]

CONFIG = {
    "scan_lines": {"fraction": (0.45, 0.55)},          # share of rows missing
    "cutoff": {
        "fraction": (0.25, 0.35),                      # share of the image cut off
        "bottom_probability": 0.5,                     # else top, left or right (same task, more variety)
    },
    "dropped_pixels": {"probability": (0.25, 0.35)},   # chance each pixel is missing
    "random_lines": {
        "full_rows": (7, 13),                          # whole missing rows
        "full_cols": (3, 12),                          # whole missing columns
        "segments": (5, 10),                           # angled line segments
        "segment_length": (40, 250),                   # px
    },
    "lakes": {
        "count": (4, 9),
        "long_semi_axis": (4, 28),                     # px
        "short_to_long_ratio": (0.2, 0.9),
    },
    "blobs": {
        "count": (34, 40),
        "radius": (1, 5),                              # px, whole numbers
    },
}


# ---------------------------------------------------------------------------
# One generator per mask type: (shape, rng) -> bool mask, True = missing
# ---------------------------------------------------------------------------

def scan_lines_mask(shape, rng):
    """Whole rows missing, chosen at random (lost scan lines)."""
    n_rows, n_cols = shape
    fraction = rng.uniform(*CONFIG["scan_lines"]["fraction"])
    rows = rng.choice(n_rows, size=round(fraction * n_rows), replace=False)

    mask = np.zeros(shape, dtype=bool)
    mask[rows, :] = True
    return mask


def cutoff_mask(shape, rng):
    """One edge of the image cut off: a band of whole rows (or columns) missing."""
    n_rows, n_cols = shape
    fraction = rng.uniform(*CONFIG["cutoff"]["fraction"])

    # Bottom as in the challenge, otherwise one of the other three sides
    if rng.random() < CONFIG["cutoff"]["bottom_probability"]:
        side = "bottom"
    else:
        side = rng.choice(["top", "left", "right"])

    mask = np.zeros(shape, dtype=bool)
    if side == "bottom":
        mask[n_rows - round(fraction * n_rows):, :] = True
    elif side == "top":
        mask[:round(fraction * n_rows), :] = True
    elif side == "left":
        mask[:, :round(fraction * n_cols)] = True
    else:
        mask[:, n_cols - round(fraction * n_cols):] = True
    return mask


def dropped_pixels_mask(shape, rng):
    """Single pixels missing at random, each one independently."""
    probability = rng.uniform(*CONFIG["dropped_pixels"]["probability"])
    return rng.random(shape) < probability


def draw_segment(mask, start, angle, length):
    """Set the pixels along a straight 1-px line (start = (row, col), angle in radians) to True."""
    # One point per step along the line's main direction, so the line is 1 px
    # thin and diagonal steps touch only at corners, like the challenge lines:
    #   steps = length * max(|sin|, |cos|)
    n_steps = int(length * max(abs(np.sin(angle)), abs(np.cos(angle))))
    t = np.linspace(0, length, n_steps + 1)
    rows = np.round(start[0] + t * np.sin(angle)).astype(int)
    cols = np.round(start[1] + t * np.cos(angle)).astype(int)

    # Keep only the part of the line inside the image
    inside = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
    mask[rows[inside], cols[inside]] = True


def random_lines_mask(shape, rng):
    """1-px lines: whole rows, whole columns, and angled segments (scratches, glitches)."""
    n_rows, n_cols = shape
    settings = CONFIG["random_lines"]
    mask = np.zeros(shape, dtype=bool)

    # Whole rows and whole columns (integers() excludes the top value, hence + 1)
    n_full_rows = rng.integers(settings["full_rows"][0], settings["full_rows"][1] + 1)
    n_full_cols = rng.integers(settings["full_cols"][0], settings["full_cols"][1] + 1)
    mask[rng.choice(n_rows, size=n_full_rows, replace=False), :] = True
    mask[:, rng.choice(n_cols, size=n_full_cols, replace=False)] = True

    # Angled segments: random start point, direction and length
    n_segments = rng.integers(settings["segments"][0], settings["segments"][1] + 1)
    for _ in range(n_segments):
        start = (rng.uniform(0, n_rows), rng.uniform(0, n_cols))
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(*settings["segment_length"])
        draw_segment(mask, start, angle, length)
    return mask


def lakes_mask(shape, rng):
    """A few large filled ellipses at random angles."""
    n_rows, n_cols = shape
    settings = CONFIG["lakes"]
    row, col = np.mgrid[0:n_rows, 0:n_cols]
    mask = np.zeros(shape, dtype=bool)

    n_lakes = rng.integers(settings["count"][0], settings["count"][1] + 1)
    for _ in range(n_lakes):
        centre_row, centre_col = rng.uniform(0, n_rows), rng.uniform(0, n_cols)
        a = rng.uniform(*settings["long_semi_axis"])                 # long semi-axis
        b = a * rng.uniform(*settings["short_to_long_ratio"])        # short semi-axis
        angle = rng.uniform(0, np.pi)

        # Rotate pixel offsets into the ellipse's own axes (u along a, v along b);
        # a pixel is inside when (u/a)^2 + (v/b)^2 <= 1
        dr, dc = row - centre_row, col - centre_col
        u = dc * np.cos(angle) + dr * np.sin(angle)
        v = -dc * np.sin(angle) + dr * np.cos(angle)
        mask |= (u / a) ** 2 + (v / b) ** 2 <= 1
    return mask


def blobs_mask(shape, rng):
    """Many small filled discs (dust, debris)."""
    n_rows, n_cols = shape
    settings = CONFIG["blobs"]
    row, col = np.mgrid[0:n_rows, 0:n_cols]
    mask = np.zeros(shape, dtype=bool)

    # Scale the number of blobs with image area so other sizes get the same density
    count = rng.integers(settings["count"][0], settings["count"][1] + 1)
    n_blobs = round(count * n_rows * n_cols / (256 * 256))
    for _ in range(n_blobs):
        centre_row, centre_col = rng.integers(0, n_rows), rng.integers(0, n_cols)
        radius = rng.integers(settings["radius"][0], settings["radius"][1] + 1)
        # Disc of whole pixels: (row - r0)^2 + (col - c0)^2 <= radius^2
        mask |= (row - centre_row) ** 2 + (col - centre_col) ** 2 <= radius ** 2
    return mask


GENERATORS = {
    "scan_lines": scan_lines_mask,
    "cutoff": cutoff_mask,
    "dropped_pixels": dropped_pixels_mask,
    "random_lines": random_lines_mask,
    "lakes": lakes_mask,
    "blobs": blobs_mask,
}


# ---------------------------------------------------------------------------
# Making masks and applying them to images
# ---------------------------------------------------------------------------

def new_seed():
    """A fresh random seed (a plain int you can print, store and reuse)."""
    return int(np.random.default_rng().integers(2**31))


def make_mask(kind, shape, seed=None):
    """
    A random mask of one type.
    kind : one of MASK_KINDS, or "random" for a random type
    shape: (rows, cols) of the image
    seed : int to make the same mask again; None picks a new random seed
    Returns (mask, kind, seed): mask is bool, True = missing; kind is the type
    used (useful with "random"); seed rebuilds it exactly.
    """
    if seed is None:
        seed = new_seed()
    rng = np.random.default_rng(seed)

    if kind == "random":
        kind = str(rng.choice(MASK_KINDS))
    if kind not in GENERATORS:
        raise ValueError(f"unknown mask type {kind!r}; choose from {MASK_KINDS} or 'random'")

    return GENERATORS[kind](shape, rng), kind, seed


def apply_mask(image, kind, seed=None):
    """
    Hide pixels of an image with a random mask of one type.
    Pixels already missing in the image (NaN) stay missing.
    Returns (masked, mask, seed):
        masked : copy of the image with NaN at every missing pixel
        mask   : bool, True = missing (old NaNs and new holes together)
        seed   : the seed used, to make the same mask again
    The newly hidden pixels that still have known values are
        mask & ~np.isnan(image)
    which are the pixels to score a prediction on.
    """
    new_holes, kind, seed = make_mask(kind, image.shape, seed)
    mask = new_holes | np.isnan(image)

    masked = image.astype(float).copy()
    masked[mask] = np.nan
    return masked, mask, seed


def show_masks(shape=(256, 256), seed=0):
    """Plot one generated mask of each type (white = missing) to check they look right."""
    fig, axes = plt.subplots(1, len(MASK_KINDS), figsize=(3 * len(MASK_KINDS), 3.3))
    for i, (ax, kind) in enumerate(zip(axes, MASK_KINDS)):
        mask, _, _ = make_mask(kind, shape, seed + i)
        ax.imshow(mask, cmap="gray", interpolation="nearest")
        ax.set_title(f"{kind}\n{mask.mean():.0%} missing", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
