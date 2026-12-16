"""
build_real_dataset.py: gather every real AFM height scan into one .npz file.

    python build_real_dataset.py            # (re)build the file once

    from build_real_dataset import load_real_dataset
    images, manifest = load_real_dataset()  # later: use for training
    browse_real_dataset()                   # notebook slider through every scan
    scan_table()                            # notebook markdown table of every scan
    removed_table()                         # notebook table of the scans left out by hand

Reads the raw scans in data/raw_scans/<source>/ (which are never changed), takes
the height channel in nm, levels each scan line, and saves them all to
data/training_data/real_scans.npz with a manifest .json beside it. Scans listed in
CONFIG["removed"] are left out.

The scans have different sizes (256-2048 px), so they can't be stacked into
one array: each scan is stored under its own key '<id>__height', the same
naming style as the challenge files ('<id>__masked', '<id>__mask').
"""

import json
import os

import numpy as np

from spm_loader import flatten_lines, load_gwy, load_ibw, load_spm


# Paths are built from this file's location (unet/), so they work from any working folder.
# Folders and file names in CONFIG and the manifest are relative to unet/.
UNET_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    "output_dir": os.path.join(UNET_DIR, "data", "training_data"),
    "output_name": "real_scans",
    "flatten": True,     # level each scan line (see spm_loader.flatten_lines)

    # Height channel read from each file type, unless a source sets its own "channel"
    "default_channels": {".spm": "Height Sensor", ".ibw": "HeightRetrace", ".gwy": "Position Z",
                         ".npz": "height_nm"},

    # Scans left out of the dataset, with the reason. The raw files are kept in
    # data/raw_scans/, they are just not saved to real_scans.npz. Add to this list
    # after looking through the scans in pipeline.ipynb, then rebuild and rerun split.py.
    "removed": {
        "data/raw_scans/dtu_oxide_films/zno33nmannealed100c45min.0_00000.spm": "incomplete scan (stopped early)",
        "data/raw_scans/dtu_oxide_films/zno33nmannealed100c45min.0_00001.spm": "incomplete scan (stopped early)",
        "data/raw_scans/bcp_pe_b_peo/230602_M3M_PE-b-PEO_annealed.0_00005.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/230602_M3M_PE-b-PEO_annealed.0_00006.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240115_s4-annealed.0_00004.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-023C-large.0_00002.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-023C-large.0_00003.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-030C-large.0_00006.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-035C-large.0_00010.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-040C-large.0_00014.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-045C-large.0_00019.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-045C-large.0_00020.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-050C-large.0_00023.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-050C-large.0_00024.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-055C-large.0_00030.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-055C-small.0_00032.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-060C-large.0_00033.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-060C-large.0_00034.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-070C-large.0_00038.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-080C-large.0_00041.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-090C-large.0_00043.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-100C-large.0_00044.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-100C-large.0_00045.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-110C-large.0_00046.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240122_s4-120C-large.0_00049.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-020C-large.0_00093.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-023C-large.0_00050.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-023C-small.0_00053.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-035C-large.0_00081.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-040C-large.0_00077.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-060C-large.0_00065.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-060C-large.0_00068.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-070C-large.0_00063.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/bcp_pe_b_peo/240123_s4-080C-large.0_00061.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/prx_tio2/SPM2_MP_20210930_S001_X002_05000.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/prx_tio2/SPM2_MP_20210930_S001_X006_010000.0_10000.spm": "visual check 2026-12-16: does not look like the challenge surfaces",
        "data/raw_scans/ito_pyramids/ito_textured_1.gwy": "visual check 2026-12-16: does not look like the challenge surfaces",
    },

    # One entry per source folder: what it is and where it came from
    "sources": {
        "bcp_pe_b_peo": {
            "folder": "data/raw_scans/bcp_pe_b_peo",
            "material": "PE-b-PEO block copolymer films",
            "reference": "A Pathway Toward Sub-10 nm Surface Nanostructures Utilizing "
                         "Block Copolymer Crystallization Control (raw data deposit)",
            "licence": "see original deposit",
        },
        "cardiff_diamond_ncd": {
            "folder": "data/raw_scans/cardiff_diamond_ncd",
            "material": "boron-doped nanocrystalline diamond films (faceted grains)",
            "reference": "Cardiff University data, figshare 27277563; doi:10.1016/j.cartre.2024.100353",
            "licence": "CC BY 4.0",
        },
        "dtu_oxide_films": {
            "folder": "data/raw_scans/dtu_oxide_films",
            "material": "TiO2 and ZnO thin films, as-deposited and annealed",
            "reference": "DTU data, figshare 24573367 (light-induced hydrophilicity of metal-oxide thin films)",
            "licence": "CC BY 4.0",
        },
        "sheffield_mapbi3": {
            "folder": "data/raw_scans/sheffield_mapbi3",
            "material": "MAPbI3 perovskite films",
            "reference": "University of Sheffield ORDA, figshare 31890619",
            "licence": "CC BY 4.0",
        },
        "sheffield_perovskite_led": {
            "folder": "data/raw_scans/sheffield_perovskite_led",
            "material": "BABr / CsPbBr3 perovskite films",
            "reference": "University of Sheffield ORDA, figshare 23946990",
            "licence": "CC BY 4.0",
        },
        "cardiff_diamond_aln": {
            "folder": "data/raw_scans/cardiff_diamond_aln",
            "channel": "Height",            # older tapping-mode files: no 'Height Sensor'
            "material": "diamond seeding / early growth on AlN",
            "reference": "Cardiff University data, figshare 27052675 (thick adherent diamond films on AlN)",
            "licence": "CC BY 4.0",
        },
        "sheffield_ba2mapb2i7": {
            "folder": "data/raw_scans/sheffield_ba2mapb2i7",
            "material": "BA2MAPb2I7 Ruddlesden-Popper perovskite films (PC and SC)",
            "reference": "University of Sheffield ORDA, figshare 32923832",
            "licence": "CC BY 4.0",
        },
        "prx_tio2": {
            "folder": "data/raw_scans/prx_tio2",
            "material": "mixed-phase TiO2 photoelectrode",
            "reference": "PRX Energy 2025 KPFM data, Zenodo 15235592 (fig. 1a,b)",
            "licence": "CC BY 4.0",
        },
        "ito_pyramids": {
            "folder": "data/raw_scans/ito_pyramids",
            "flip_sign": True,              # inverted pyramids (pits): flip to get raised facets
            "material": "textured ITO substrate, inverted pyramids (15 um scan)",
            "reference": "Zenodo 24483404 (Fig. 14); 24469017 is restricted, not downloaded",
            "licence": "CC BY 4.0",
        },
        # Luna Wang's prepared 256x256 maps (team OneDrive). Each original also has
        # cropped / flipped copies ('__augNN'), which must stay in the same split group
        # as their original (not yet handled in split.py).
        # Pixel size is not recorded, so scan size is unknown (NaN).
        "luna_afmlevel": {
            "folder": "data/raw_scans/luna_afmlevel",
            "material": "afMLevel AFM maps (levelled)",
            "reference": "Luna Wang, team OneDrive 'Waals epitaxy of 2D materials&afmlevel dataset'",
            "licence": "unknown: ask Luna",
        },
        "luna_rajan2025_tise2": {
            "folder": "data/raw_scans/luna_rajan2025_tise2",
            "material": "TiSe2 / TiTe2 / Cr2Te3 2D-material films (Rajan 2025)",
            "reference": "Luna Wang, team OneDrive 'Waals epitaxy of 2D materials&afmlevel dataset'",
            "licence": "unknown: ask Luna",
        },
    },
}


def load_npz(path, channel, flatten):
    """
    Load a prepared height map saved as .npz (array `channel`, already in nm).
    Returns (image, info) like load_spm; the scan size is not stored, so it is NaN.
    """
    image = np.load(path)[channel].astype(float)
    if flatten:
        image = flatten_lines(image)
    info = {"unit": "nm", "scan_size_nm": np.nan, "pixel_nm": np.nan}
    return image, info


def load_height(path, details, flatten):
    """
    Height map in nm of one raw file. The reader is chosen by the extension
    (.spm Bruker, .ibw Asylum, .gwy Gwyddion, .npz prepared map), the channel
    by the source or file type.
    """
    extension = os.path.splitext(path)[1]
    channel = details.get("channel", CONFIG["default_channels"][extension])
    loaders = {".spm": load_spm, ".ibw": load_ibw, ".gwy": load_gwy, ".npz": load_npz}
    height, info = loaders[extension](path, channel, flatten)

    # Pits become bumps: z -> -z (for sources marked flip_sign)
    if details.get("flip_sign", False):
        height = -height
    return height, info


def build():
    """Load every scan of every source and save them to one .npz plus a manifest."""
    arrays = {}
    manifest = []

    for source, details in CONFIG["sources"].items():
        folder = details["folder"]
        files = sorted(f for f in os.listdir(os.path.join(UNET_DIR, folder))
                       if f.endswith(tuple(CONFIG["default_channels"])))

        n_kept = 0
        for file in files:
            # Scans removed by hand (see CONFIG["removed"]) are skipped
            relative_path = f"{folder}/{file}"
            if relative_path in CONFIG["removed"]:
                print(f"  removed {relative_path}: {CONFIG['removed'][relative_path]}")
                continue

            height, info = load_height(os.path.join(UNET_DIR, relative_path), details, CONFIG["flatten"])

            # Also skip scans that were stopped early: fewer scan lines than points
            # per line (e.g. 256x8). Add them to CONFIG["removed"] so the record is complete.
            if height.shape[0] < height.shape[1]:
                print(f"  skipped incomplete scan {file} ({height.shape[1]}x{height.shape[0]} px)")
                continue

            # Ids like 'cardiff_diamond_ncd_0003', in file-name order
            scan_id = f"{source}_{n_kept:04d}"
            n_kept += 1
            arrays[f"{scan_id}__height"] = height.astype(np.float32)

            lo, hi = np.percentile(height, [1, 99])
            manifest.append({
                "id": scan_id,
                "source": source,
                "file": relative_path,
                "material": details["material"],
                "shape": list(height.shape),
                "scan_size_nm": round(float(info["scan_size_nm"]), 3),
                "pixel_nm": round(float(info["pixel_nm"]), 4),
                "unit": info["unit"],
                "height_range_nm": round(float(hi - lo), 2),   # 1st-99th percentile
                "flattened": CONFIG["flatten"],
                "reference": details["reference"],
                "licence": details["licence"],
            })
        print(f"{source:<26}{n_kept:>4} scans")

    # Save: compressed npz for the arrays, readable json for the details
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    stem = os.path.join(CONFIG["output_dir"], CONFIG["output_name"])
    np.savez_compressed(f"{stem}.npz", **arrays)
    with open(f"{stem}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"saved {len(manifest)} scans to {stem}.npz and {stem}_manifest.json")


def removed_table():
    """Notebook table (markdown) of the scans left out by hand, with the reason."""
    from IPython.display import Markdown, display

    lines = ["| # | file | reason |", "|---|---|---|"]
    for i, (file, reason) in enumerate(CONFIG["removed"].items()):
        lines.append(f"| {i} | {file} | {reason} |")
    display(Markdown("\n".join(lines)))


def load_real_dataset(source=None):
    """
    Load the saved scans back.
    Returns (images, manifest):
        images   : dict {scan id: 2D float32 height map in nm}
        manifest : dict {scan id: details (source, file, pixel_nm, ...)}
    source: only scans from this source, e.g. 'cardiff_diamond_ncd' (default: all)
    Scans listed in CONFIG["removed"] are always left out, even if the saved
    file is older than the list (then a reminder to rebuild is printed).
    """
    stem = os.path.join(CONFIG["output_dir"], CONFIG["output_name"])
    with open(f"{stem}_manifest.json") as f:
        manifest = {entry["id"]: entry for entry in json.load(f)}

    # Leave out removed scans that are still in an old saved file
    stale = [k for k, v in manifest.items() if v["file"] in CONFIG["removed"]]
    if stale:
        print(f"left out {len(stale)} removed scans still in {stem}.npz: "
              f"run build_real_dataset.py and split.py to update the files")
        manifest = {k: v for k, v in manifest.items() if k not in stale}

    if source is not None:
        manifest = {k: v for k, v in manifest.items() if v["source"] == source}

    z = np.load(f"{stem}.npz")
    images = {scan_id: z[f"{scan_id}__height"] for scan_id in manifest}
    return images, manifest


def scan_table(source=None):
    """
    Notebook table (markdown) of every saved scan: id, file, file type,
    material, pixels, scan size, pixel size and height range.
    source: only scans from this source (default: all)
    """
    from IPython.display import Markdown, display

    _images, manifest = load_real_dataset(source)

    # File type from the extension: .spm = Bruker NanoScope, .ibw = Asylum Research
    file_types = {".spm": "Bruker .spm", ".ibw": "Asylum .ibw", ".gwy": "Gwyddion .gwy",
                  ".npz": "prepared .npz"}

    lines = [
        "| # | id | file | type | material | pixels | scan size (um) | nm/px | height range (nm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, entry in enumerate(manifest.values()):
        file = os.path.basename(entry["file"])
        file_type = file_types[os.path.splitext(file)[1]]
        pixels = f"{entry['shape'][1]}x{entry['shape'][0]}"
        lines.append(f"| {i} | {entry['id']} | {file} | {file_type} | {entry['material']} | {pixels} "
                     f"| {entry['scan_size_nm'] / 1000:g} | {entry['pixel_nm']:.2f} | {entry['height_range_nm']:.1f} |")
    display(Markdown("\n".join(lines)))


def browse_real_dataset(source=None, cmap="afmhot", width_px=450):
    """
    Notebook viewer: a slider that steps through every saved scan one at a time.
    source: only scans from this source, e.g. 'bcp_pe_b_peo' (default: all)
    width_px: width the picture is shown at on screen
    Click the slider and use the arrow keys to step one scan at a time.
    """
    import io

    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import display

    images, manifest = load_real_dataset(source)
    ids = list(images)

    def draw_png(index):
        """Draw one scan with matplotlib and return the picture as PNG bytes."""
        scan_id = ids[index]
        height = images[scan_id]
        entry = manifest[scan_id]

        # Colour range clipped to the 1st-99th percentile so spikes don't wash out contrast
        lo, hi = np.percentile(height, [1, 99])
        size_um = entry["scan_size_nm"] / 1000

        # Axes in um, or in pixels when the scan size is unknown (NaN, e.g. Luna's .npz maps)
        if np.isnan(size_um):
            extent, unit = [0, height.shape[1], height.shape[0], 0], "px"
        else:
            extent, unit = [0, size_um, size_um, 0], "um"

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(height, cmap=cmap, vmin=lo, vmax=hi,
                       extent=extent, interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="height (nm)")
        ax.set_xlabel(f"x ({unit})")
        ax.set_ylabel(f"y ({unit})")
        ax.set_title(f"#{index} of {len(ids)}  {scan_id}\n"
                     f"{os.path.basename(entry['file'])}\n"
                     f"{entry['material']}\n"
                     f"{size_um:g} um, {entry['shape'][1]}x{entry['shape'][0]} px, "
                     f"{entry['pixel_nm']:.2f} nm/px, range {entry['height_range_nm']:.1f} nm",
                     fontsize=8)
        plt.tight_layout()

        # Save to PNG bytes and close the figure, so the notebook never shows it directly
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=90)
        plt.close(fig)
        return buffer.getvalue()

    # One image widget whose picture is swapped when the slider moves, so
    # pictures are replaced in place instead of piling up below each other
    # Fixed on-screen width, otherwise the editor may stretch the picture to fill the page
    picture = widgets.Image(value=draw_png(0), format="png",
                            layout=widgets.Layout(width=f"{width_px}px", height="auto"))
    slider = widgets.IntSlider(value=0, min=0, max=len(ids) - 1, description="scan",
                               continuous_update=False, layout=widgets.Layout(width="600px"))

    def on_slider_change(change):
        picture.value = draw_png(change["new"])

    slider.observe(on_slider_change, names="value")
    display(widgets.VBox([slider, picture]))


if __name__ == "__main__":
    build()
