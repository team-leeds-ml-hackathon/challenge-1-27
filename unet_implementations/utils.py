"""
utils.py: helpers the UNet code needs, so unet_implementations/ works on its own.

    from utils import load_all, load_manifest, load_array, biharmonic_fill
    show_challenge_panel()          # notebook: every hackathon image in one panel

The loaders and biharmonic_fill are copies of the ones in ../src/trustfill/
(biharmonic_fill: reconstruct/biharmonic.py), kept
here so nothing in unet_implementations/ imports from outside the folder. If one is changed,
change the other too, so training and the classical methods use the same fill.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from skimage.restoration import inpaint


# Folder holding the challenge files (<dataset>.npz, <dataset>_manifest.json),
# found from this file's own location so it works from any working folder
UNET_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(UNET_DIR, "data", "competition_data")


# ---------------------------------------------------------------------------
# Loading the challenge data (copied from methods.py)
# ---------------------------------------------------------------------------

def load_manifest(dataset, data_dir=DATA_DIR):
    """Manifest as a dict: {image id: entry with mask_kind, missing_fraction, ...}"""
    with open(f"{data_dir}/{dataset}_manifest.json") as f:
        return {entry["id"]: entry for entry in json.load(f)}


def load_array(dataset, image_id, data_dir=DATA_DIR):
    """
    Load one image from a dataset.
    image_id can be a full id ("topography_0003") or just a number (3).
    Returns (masked, mask, info):
        masked : 2D float array, NaN where pixels are missing
        mask   : 2D bool array, True where pixels are missing
        info   : the manifest entry (mask_kind, missing_fraction, ...)
    """
    # A number becomes the full id, e.g. 3 -> "topography_0003"
    if not isinstance(image_id, str):
        image_id = f"{dataset}_{image_id:04d}"

    # np.load only reads the two arrays we ask for, not the whole file
    z = np.load(f"{data_dir}/{dataset}.npz")
    masked = z[f"{image_id}__masked"]
    mask = z[f"{image_id}__mask"]

    info = load_manifest(dataset, data_dir)[image_id]
    return masked, mask, info


def load_all(dataset, data_dir=DATA_DIR):
    """
    Load every image of a dataset into stacked arrays (all images share one shape).
    Returns (ids, masked, mask):
        ids    : list of N image ids, in order
        masked : (N, H, W) float array, NaN = missing
        mask   : (N, H, W) bool array, True = missing
    """
    z = np.load(f"{data_dir}/{dataset}.npz")
    ids = sorted({name.rsplit("__", 1)[0] for name in z.files})

    # Stack along a new first axis so whole-dataset maths needs no loops
    masked = np.stack([z[f"{sid}__masked"] for sid in ids])
    mask = np.stack([z[f"{sid}__mask"] for sid in ids])
    return ids, masked, mask


# ---------------------------------------------------------------------------
# Classical pre-fill (copied from src/trustfill/reconstruct/biharmonic.py)
# ---------------------------------------------------------------------------

def biharmonic_fill(image, mask):
    """
    Fill the missing pixels (mask == True) by solving the biharmonic equation
    (laplacian^2 z = 0 inside each gap, matching the known pixels at its edge).
    Same steps as the shared reconstruct/biharmonic.py: each separate gap is
    solved on its own, and the known pixels are returned exactly as they were.
    """
    if not mask.any():
        return image.astype(float).copy()

    # The solver ignores the values inside the gaps, but NaN there can upset
    # the linear algebra, so set them to 0 first
    work = image.astype(float).copy()
    work[mask] = 0.0
    filled = inpaint.inpaint_biharmonic(work, mask, split_into_regions=True)
    filled[~mask] = image[~mask]
    return filled


# ---------------------------------------------------------------------------
# Viewing the challenge data
# ---------------------------------------------------------------------------

def show_challenge_panel(dataset="topography", n_cols=9, cmap="afmhot"):
    """
    Notebook panel of every challenge image (gaps left blank), numbered, so the
    real scans in the slider below can be compared against the target surfaces.
    """
    ids, masked, _mask = load_all(dataset)
    manifest = load_manifest(dataset)
    n_rows = int(np.ceil(len(ids) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2.2 * n_rows))
    for ax in axes.flat:
        ax.axis("off")
    for i, (image_id, image) in enumerate(zip(ids, masked)):
        # Colour range clipped to the 1st-99th percentile of the visible pixels
        lo, hi = np.nanpercentile(image, [1, 99])
        ax = axes.flat[i]
        ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(f"#{i}  {manifest[image_id]['mask_kind']}\nrange {hi - lo:.0f}", fontsize=8)
    fig.suptitle(f"All {len(ids)} challenge images ({dataset}); blank = missing", y=1.0)
    plt.tight_layout()
    plt.show()
