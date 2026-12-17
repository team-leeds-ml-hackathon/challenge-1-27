"""
split.py: the fixed train / validation split, made once and saved.

    python split.py                   # (re)make the split once

    from split import load_split
    split = load_split()              # later, in the training scripts

Real scans (data/training_data/real_scans.npz): whole scans go to train or
validation. Scans of the same film or sample are kept together in a 'group'
so near-copies never end up on both sides. About 20% of the groups of each
source go to validation. The challenge images are not split: they are all
used for training (training_samples.py).

Saved: data/training_data/split.json (who goes where, plus the seed).
"""

import json
import os
import re

import numpy as np

from build_real_dataset import load_real_dataset

# Paths are built from this file's location (unet_implementations/), so they work from any working folder
UNET_DIR = os.path.dirname(os.path.abspath(__file__))


CONFIG = {
    "seed": 0,                          # change to get a different (but fixed) split
    "val_fraction": 0.2,                # share of scans per source that go to validation
    "min_groups_for_val": 3,            # sources with fewer groups go all to training
    "real_manifest": os.path.join(UNET_DIR, "data", "training_data", "real_scans_manifest.json"),
    "output_dir": os.path.join(UNET_DIR, "data", "training_data"),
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
        cardiff_diamond_aln, sheffield_ba2mapb2i7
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
        # Sources with only 1-2 groups are too small to split: they all go
        # to training.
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
# Make, save and load
# ---------------------------------------------------------------------------

def make_split():
    """Make the split and save it (split.json)."""
    rng = np.random.default_rng(CONFIG["seed"])
    real = split_real_scans(rng)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(f"{CONFIG['output_dir']}/split.json", "w") as f:
        json.dump({"config": CONFIG, "real_scans": real}, f, indent=1)

    # Summary: real scans per source
    print(f"{'source':<26}{'train':>7}{'val':>6}   validation groups")
    for source in dict.fromkeys(v["source"] for v in real.values()):
        rows = [v for v in real.values() if v["source"] == source]
        n_val = sum(v["split"] == "val" for v in rows)
        val_groups = sorted({v["group"] for v in rows if v["split"] == "val"})
        print(f"{source:<26}{len(rows) - n_val:>7}{n_val:>6}   {', '.join(val_groups)}")


def load_split():
    """
    Load the saved split.
    Returns a dict with "real_scans": {scan id: {"source", "file", "group", "split"}}
    (removed scans are always left out).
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
    return split


if __name__ == "__main__":
    make_split()
