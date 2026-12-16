"""
split.py: the fixed train / validation split, made once and saved.

    python split.py                   # (re)make the split once

    from split import load_split
    split, reserved = load_split()    # later, in the training scripts

Two kinds of data are split differently:

1. Real scans (training_data/real_scans.npz): whole scans go to train or
   validation. Scans of the same film or sample are kept together in a 'group'
   so near-copies never end up on both sides. About 20% of the groups of each
   source go to validation.

2. Challenge images (competition_data/<dataset>.npz): all of them are used for training,
   but in each image a fixed set of visible pixels is 'reserved' for
   validation. Reserved pixels must never be used in training, neither as input
   nor as targets: the training sampler treats them as missing. Validation then
   asks the model to predict exactly those pixels, which mimics the real task
   (unseen pixels in images it has trained on). The reserved holes copy the
   image's own mask type, but smaller for the large types.

Saved: training_data/split.json (who goes where, plus the seeds) and
training_data/challenge_reserved.npz ('<id>__reserved', bool, True = reserved).
"""

import json
import os
import re

import numpy as np

from build_real_dataset import load_real_dataset
from masks import make_mask
from utils import load_all, load_manifest

# Paths are built from this file's location (unet/), so they work from any working folder
UNET_DIR = os.path.dirname(os.path.abspath(__file__))


CONFIG = {
    "seed": 0,                          # change to get a different (but fixed) split
    "val_fraction": 0.2,                # share of scans per source that go to validation
    "min_groups_for_val": 3,            # sources with fewer groups go all to training
    "real_manifest": os.path.join(UNET_DIR, "data", "training_data", "real_scans_manifest.json"),
    "challenge_dataset": "topography",
    "data_dir": os.path.join(UNET_DIR, "data", "competition_data"),
    "output_dir": os.path.join(UNET_DIR, "data", "training_data"),

    # Reserved holes in the challenge images. The small mask types are copied
    # whole (8%, 4%, 2%). The large ones would remove too many training pixels,
    # so only part of them is reserved:
    "reserve_scan_lines_rows": 0.10,    # share of all rows, taken from visible rows
    "reserve_cutoff_rows": 0.10,        # band of rows just above the cut-off edge
    "reserve_dropped_pixels": 0.07,     # chance each visible pixel is reserved
}


# ---------------------------------------------------------------------------
# Real scans: groups and split
# ---------------------------------------------------------------------------

def scan_group(entry):
    """
    Name of the group a scan belongs to; scans in one group stay together.
        bcp_pe_b_peo              date + temperature, e.g. '240122_045C'
                                  (same film, but each temperature is a different state)
        cardiff_diamond_ncd       sample, e.g. '230929B_A'
        dtu_oxide_films           film material + thickness, e.g. 'tio2_105'
                                  (as-deposited and annealed scans of one film together)
        sheffield_mapbi3          each scan is its own sample
        sheffield_perovskite_led  composition, e.g. 'BABr_80'
        prx_tio2                  sample, e.g. 'S001' (both scans are one sample)
        cardiff_diamond_aln, sheffield_ba2mapb2i7, ito_pyramids
                                  each scan is its own sample
    """
    source = entry["source"]
    name = os.path.basename(entry["file"])

    if source == "bcp_pe_b_peo":
        date = name.split("_")[0]
        temperature = re.search(r"-(\d{3}C)-", name)
        return f"{date}_{temperature.group(1)}" if temperature else date
    if source == "cardiff_diamond_ncd":
        return name.split(".")[0]
    if source == "dtu_oxide_films":
        film = re.search(r"(tio2|zno)\s*([\d.]+)", name.lower())
        return f"{film.group(1)}_{round(float(film.group(2)))}" if film else name
    if source == "sheffield_perovskite_led":
        return re.match(r"BABr_\d+", name).group(0)
    if source == "prx_tio2":
        return re.search(r"_(S\d+)_", name).group(1)
    return name


def split_real_scans(rng):
    """
    Pick validation groups for each source until ~val_fraction of its scans are in.
    Returns {scan id: {"source", "file", "group", "split"}}.
    """
    with open(CONFIG["real_manifest"]) as f:
        manifest = json.load(f)

    result = {}
    for source in dict.fromkeys(entry["source"] for entry in manifest):
        entries = [entry for entry in manifest if entry["source"] == source]
        groups = {}
        for entry in entries:
            groups.setdefault(scan_group(entry), []).append(entry)

        # Go through the groups in random order and add whole groups to
        # validation until the target is reached. Skip a group that would
        # overshoot the target by more than half (always take at least one).
        # Sources with only 1-2 groups (e.g. the single ITO pyramid scan) are
        # too small to split: they all go to training.
        target = CONFIG["val_fraction"] * len(entries)
        val_groups, n_val = [], 0
        if len(groups) < CONFIG["min_groups_for_val"]:
            target = 0
        for name in rng.permutation(sorted(groups)):
            size = len(groups[name])
            if n_val >= target:
                break
            if n_val == 0 or n_val + size <= 1.5 * target:
                val_groups.append(name)
                n_val += size

        for name, group_entries in groups.items():
            for entry in group_entries:
                result[entry["id"]] = {"source": source, "file": entry["file"], "group": name,
                                       "split": "val" if name in val_groups else "train"}
    return result


# ---------------------------------------------------------------------------
# Challenge images: reserved holes
# ---------------------------------------------------------------------------

def reserved_holes(mask, kind, seed):
    """
    Visible pixels of one challenge image to reserve for validation, shaped
    like the image's own mask type. mask is the real mask (True = missing).
    Returns a bool array, True = reserved (always a visible pixel).
    """
    rng = np.random.default_rng(seed)
    n_rows, n_cols = mask.shape
    visible = ~mask
    reserved = np.zeros(mask.shape, dtype=bool)

    if kind == "scan_lines":
        # A few of the still-visible rows
        visible_rows = np.where(visible.all(axis=1))[0]
        n_reserve = round(CONFIG["reserve_scan_lines_rows"] * n_rows)
        reserved[rng.choice(visible_rows, size=n_reserve, replace=False), :] = True

    elif kind == "cutoff":
        # A band just above the missing rows: the same 'extend from the edge' task
        cut_rows = np.where(mask.all(axis=1))[0]
        first_cut = cut_rows.min()
        n_reserve = round(CONFIG["reserve_cutoff_rows"] * n_rows)
        reserved[first_cut - n_reserve:first_cut, :] = True

    elif kind == "dropped_pixels":
        reserved = rng.random(mask.shape) < CONFIG["reserve_dropped_pixels"]

    else:
        # random_lines, lakes, blobs: a whole new mask of the same type
        reserved, _, _ = make_mask(kind, mask.shape, seed)

    # Only pixels we actually know can be reserved
    return reserved & visible


def reserve_challenge_pixels():
    """Reserved holes for every challenge image. Returns ({id: reserved}, {id: details})."""
    dataset = CONFIG["challenge_dataset"]
    ids, _masked, masks = load_all(dataset, CONFIG["data_dir"])
    manifest = load_manifest(dataset, CONFIG["data_dir"])

    reserved, details = {}, {}
    for i, image_id in enumerate(ids):
        kind = manifest[image_id]["mask_kind"]
        seed = CONFIG["seed"] * 1000 + i          # fixed, different for every image
        reserved[image_id] = reserved_holes(masks[i], kind, seed)
        details[image_id] = {
            "mask_kind": kind,
            "seed": seed,
            "reserved_pixels": int(reserved[image_id].sum()),
            "reserved_fraction_of_visible": round(float(reserved[image_id].sum() / (~masks[i]).sum()), 4),
        }
    return reserved, details


# ---------------------------------------------------------------------------
# Make, save and load
# ---------------------------------------------------------------------------

def make_split():
    """Make the split and save it (split.json + challenge_reserved.npz)."""
    rng = np.random.default_rng(CONFIG["seed"])
    real = split_real_scans(rng)
    reserved, challenge = reserve_challenge_pixels()

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(f"{CONFIG['output_dir']}/split.json", "w") as f:
        json.dump({"config": CONFIG, "real_scans": real, "challenge": challenge}, f, indent=1)
    np.savez_compressed(f"{CONFIG['output_dir']}/challenge_reserved.npz",
                        **{f"{image_id}__reserved": r for image_id, r in reserved.items()})

    # Summary: real scans per source, and reserved pixels per mask type
    print(f"{'source':<26}{'train':>7}{'val':>6}   validation groups")
    for source in dict.fromkeys(v["source"] for v in real.values()):
        rows = [v for v in real.values() if v["source"] == source]
        n_val = sum(v["split"] == "val" for v in rows)
        val_groups = sorted({v["group"] for v in rows if v["split"] == "val"})
        print(f"{source:<26}{len(rows) - n_val:>7}{n_val:>6}   {', '.join(val_groups)}")

    print(f"\n{CONFIG['challenge_dataset']}: {len(challenge)} images, all used for training")
    print(f"{'mask type':<16}{'images':>7}{'reserved % of visible pixels':>32}")
    for kind in sorted({d["mask_kind"] for d in challenge.values()}):
        fractions = [d["reserved_fraction_of_visible"] for d in challenge.values() if d["mask_kind"] == kind]
        print(f"{kind:<16}{len(fractions):>7}{100 * np.mean(fractions):>31.1f}%")


def load_split():
    """
    Load the saved split.
    Returns (split, reserved):
        split    : dict with "real_scans" {scan id: {"source", "file", "group", "split"}}
                   (removed scans are always left out)
                   and "challenge" {image id: {"mask_kind", "seed", ...}}
        reserved : {challenge image id: bool array, True = reserved for validation}
    """
    with open(f"{CONFIG['output_dir']}/split.json") as f:
        split = json.load(f)

    # Keep only real scans that are still in the dataset under the same id and
    # file, so a scan added to build_real_dataset.CONFIG["removed"] is left out
    # even before split.py is rerun, and renumbered ids are never mixed up
    _images, kept = load_real_dataset()
    dropped = [k for k, v in split["real_scans"].items()
               if k not in kept or kept[k]["file"] != v["file"]]
    if dropped:
        print(f"left out {len(dropped)} real scans that are no longer in the dataset: rerun split.py")
        split["real_scans"] = {k: v for k, v in split["real_scans"].items() if k not in dropped}

    z = np.load(f"{CONFIG['output_dir']}/challenge_reserved.npz")
    reserved = {image_id: z[f"{image_id}__reserved"] for image_id in split["challenge"]}
    return split, reserved


if __name__ == "__main__":
    make_split()
