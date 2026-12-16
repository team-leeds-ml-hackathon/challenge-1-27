"""
spm_loader.py: load and view the real AFM scans in data/raw_scans/.

    from spm_loader import list_scans, load_spm, show_scans

    paths = list_scans()                        # table of every scan
    height, info = load_spm(paths[0])           # height map in nm
    show_scans(["020C-small", "023C-large"])    # look at one or a few
    height, info = load_ibw("scan.ibw")         # Asylum .ibw files (needs igor2)
    height, info = load_gwy("scan.gwy")         # Gwyddion .gwy files (needs gwyfile)

Most files are Bruker NanoScope .spm files: a text header followed by raw
integer images. Each file holds 3 channels (Height Sensor, Amplitude Error,
Phase); the header says where each channel starts and how to turn the
integers into physical units.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np


# Paths are built from this file's location (unet/), so they work from any working folder
UNET_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    "folder": os.path.join(UNET_DIR, "data", "raw_scans", "bcp_pe_b_peo"),   # default folder for list_scans / show_scans
    "channel": "Height Sensor",     # default channel to load
    "flatten": True,                # remove tilt / line offsets when loading
    "cmap": "afmhot",
}


# ---------------------------------------------------------------------------
# Reading the header
# ---------------------------------------------------------------------------

def read_header(path):
    """
    Split the text header into (general, channels):
        general  : the part before the first channel (scanner settings,
                   sensitivities, ...)
        channels : list of text blocks, one per stored channel
    """
    # The header is plain text that ends with "\*File list end"
    with open(path, "rb") as f:
        raw = f.read(400_000)
    text = raw[:raw.find(b"\\*File list end")].decode("latin-1")

    # Each channel's block starts with "\*Ciao image list"
    parts = text.split("\\*Ciao image list")
    return parts[0], parts[1:]


def header_value(block, key):
    """The text after '\\key:' in a header block, e.g. header_value(b, 'Samps/line') -> '512'."""
    match = re.search(r"\\" + re.escape(key) + r": *(.*)", block)
    return match.group(1).strip() if match else None


def scan_size_nm(block):
    """Scan size of a channel in nm. The header writes e.g. '500 500 nm' or '40 40 ~m' (~m = um)."""
    width, _height, unit = header_value(block, "Scan Size").split()
    to_nm = {"nm": 1.0, "~m": 1000.0, "um": 1000.0}[unit]
    return float(width) * to_nm


# ---------------------------------------------------------------------------
# Loading a channel
# ---------------------------------------------------------------------------

def load_spm(path, channel=None, flatten=None):
    """
    Load one channel of a .spm file as a 2D float array in physical units.
    Returns (image, info):
        image : 2D float array (nm for height, degrees for phase)
        info  : dict with name, channel, unit, scan_size_nm, pixel_nm, shape
    """
    channel = channel or CONFIG["channel"]
    flatten = CONFIG["flatten"] if flatten is None else flatten
    general, channels = read_header(path)

    # Find the block of the channel we want, e.g. '\@2:Image Data: S [ZSensor] "Height Sensor"'
    names = [re.search(r'@2:Image Data: .*"(.*)"', b).group(1) for b in channels]
    if channel not in names:
        raise ValueError(f"{channel!r} not in {os.path.basename(path)}; channels are {names}")
    block = channels[names.index(channel)]

    # Where the image is stored and its size
    offset = int(header_value(block, "Data offset"))
    length = int(header_value(block, "Data length"))
    n_cols = int(header_value(block, "Samps/line"))
    n_rows = int(header_value(block, "Number of lines"))

    # Integers are little-endian; their size follows from the stored length
    # (the 'Bytes/pixel' line can say 2 even when 4 bytes are stored)
    bytes_stored = length // (n_rows * n_cols)
    dtype = {2: "<i2", 4: "<i4"}[bytes_stored]
    with open(path, "rb") as f:
        f.seek(offset)
        counts = np.frombuffer(f.read(length), dtype=dtype).reshape(n_rows, n_cols)

    # Unit conversion, from a line like
    #   \@2:Z scale: V [Sens. ZsensSens] (5.7e-09 V/LSB) 0.003128586 V
    # The last number is the full range of the integers in volts, and the
    # sensitivity (e.g. '\@Sens. ZsensSens: V 867.8 nm/V') turns volts into nm:
    #   value = counts * (full range / 2^(8 * bytes per pixel)) * sensitivity
    z_scale = re.search(r"@2:Z scale: V \[Sens\. (.*?)\] \(.*?\) *([-\d.e+]+) *(\S*)", block)
    sens_name, full_range, range_unit = z_scale.group(1), float(z_scale.group(2)), z_scale.group(3)
    if range_unit == "mV":
        full_range, range_unit = full_range / 1000, "V"
    bits = 8 * int(header_value(block, "Bytes/pixel"))

    # Sensitivity of this channel; channels without one (e.g. phase) keep their own unit
    sens = re.search(r"@Sens\. " + re.escape(sens_name) + r": V *([-\d.e+]+) *(\S*)", general)
    if sens and sens.group(2):
        sensitivity, unit = float(sens.group(1)), sens.group(2).split("/")[0]
    else:
        sensitivity, unit = 1.0, range_unit

    image = counts.astype(float) * (full_range / 2**bits) * sensitivity

    # Rows are stored bottom-up; flip so row 0 is the top of the image (as
    # NanoScope and Gwyddion show it)
    image = np.flipud(image)

    if flatten:
        image = flatten_lines(image)

    size = scan_size_nm(block)
    info = {
        "name": os.path.basename(path),
        "channel": channel,
        "unit": unit,
        "scan_size_nm": size,
        "pixel_nm": size / n_cols,
        "shape": image.shape,
    }
    return image, info


def load_ibw(path, channel="HeightRetrace", flatten=None):
    """
    Load one channel of an Asylum Research (Igor) .ibw file, height in nm.
    Returns (image, info) like load_spm. Needs the igor2 package.
    """
    from igor2 import binarywave

    flatten = CONFIG["flatten"] if flatten is None else flatten
    wave = binarywave.load(path)["wave"]

    # wData has shape (x points, y lines, channels); channel names are in labels[2]
    names = [label.decode() for label in wave["labels"][2][1:]]

    # Some files keep stray letters after a label (e.g. 'HeightRetracece'), so
    # if there is no exact match, take the one name that starts with the channel
    if channel not in names:
        starts = [name for name in names if name.startswith(channel)]
        if len(starts) != 1:
            raise ValueError(f"{channel!r} not in {os.path.basename(path)}; channels are {names}")
        channel = starts[0]
    data = wave["wData"][:, :, names.index(channel)].astype(float)

    # Igor stores x along the first axis and the first line at the bottom:
    # transpose so rows are scan lines, then flip so row 0 is the top
    image = np.flipud(data.T)

    # Heights are stored in metres
    unit = wave["wave_header"]["dataUnits"][0].decode()
    if unit == "m":
        image, unit = image * 1e9, "nm"

    if flatten:
        image = flatten_lines(image)

    # Pixel size (sfA, in m) times number of points gives the scan size
    pixel_nm = wave["wave_header"]["sfA"][0] * 1e9
    info = {
        "name": os.path.basename(path),
        "channel": channel,
        "unit": unit,
        "scan_size_nm": pixel_nm * image.shape[1],
        "pixel_nm": pixel_nm,
        "shape": image.shape,
    }
    return image, info


def load_gwy(path, channel="Position Z", flatten=None):
    """
    Load one channel of a Gwyddion .gwy file, height in nm.
    Returns (image, info) like load_spm. Needs the gwyfile package.
    """
    import gwyfile

    flatten = CONFIG["flatten"] if flatten is None else flatten
    channels = gwyfile.util.get_datafields(gwyfile.load(path))
    if channel not in channels:
        raise ValueError(f"{channel!r} not in {os.path.basename(path)}; channels are {list(channels)}")
    field = channels[channel]

    # Gwyddion stores heights and lengths in SI units (metres); row 0 is already the top
    image = np.array(field.data, dtype=float)
    unit = field["si_unit_z"]["unitstr"]
    if unit == "m":
        image, unit = image * 1e9, "nm"

    if flatten:
        image = flatten_lines(image)

    size = field.xreal * 1e9          # scan width in nm
    info = {
        "name": os.path.basename(path),
        "channel": channel,
        "unit": unit,
        "scan_size_nm": size,
        "pixel_nm": size / image.shape[1],
        "shape": image.shape,
    }
    return image, info


def flatten_lines(image):
    """
    Remove the sample tilt and the offset between scan lines.
    For every row fit a straight line z = a + b*x and subtract it, the usual
    first step in AFM processing ('flatten' in NanoScope, 'align rows' in Gwyddion).
    """
    x = np.arange(image.shape[1])

    # np.polyfit fits all rows at once when given them as columns:
    # coefficients[0] = slopes b, coefficients[1] = offsets a
    coefficients = np.polyfit(x, image.T, deg=1)
    background = coefficients[0][:, None] * x[None, :] + coefficients[1][:, None]
    return image - background


# ---------------------------------------------------------------------------
# Finding and viewing scans
# ---------------------------------------------------------------------------

def scan_paths(folder=None):
    """Sorted list of every .spm file in the folder."""
    folder = folder or CONFIG["folder"]
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".spm"))


def find_scan(name, folder=None):
    """Path of the one scan whose file name contains `name` (e.g. '020C-small' or '00095')."""
    matches = [p for p in scan_paths(folder) if name in os.path.basename(p)]
    if len(matches) != 1:
        raise ValueError(f"{name!r} matches {len(matches)} scans: {[os.path.basename(m) for m in matches]}")
    return matches[0]


def list_scans(folder=None):
    """Print one line per scan (index, size, pixels, height range) and return the paths."""
    paths = scan_paths(folder)
    print(f"{'#':>3}  {'file':<48}{'size':>9}{'pixels':>11}{'height range':>15}")
    for i, path in enumerate(paths):
        height, info = load_spm(path)
        lo, hi = np.percentile(height, [1, 99])
        size = f"{info['scan_size_nm'] / 1000:g} um"
        pixels = f"{info['shape'][1]}x{info['shape'][0]}"
        print(f"{i:>3}  {info['name']:<48}{size:>9}{pixels:>11}{hi - lo:>12.1f} {info['unit']}")
    return paths


def show_scans(scans, channel=None, flatten=None, folder=None):
    """
    Plot one or a few scans side by side, axes in um.
    scans: a name ('020C-small'), an index into list_scans(), a path, or a list of these.
    """
    if not isinstance(scans, (list, tuple)):
        scans = [scans]

    # Turn every entry into a file path
    paths = []
    for scan in scans:
        if isinstance(scan, int):
            paths.append(scan_paths(folder)[scan])
        elif os.path.exists(scan):
            paths.append(scan)
        else:
            paths.append(find_scan(scan, folder))

    # Up to 4 panels per row
    n_cols = min(len(paths), 4)
    n_rows = int(np.ceil(len(paths) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.2 * n_rows), squeeze=False)

    for ax, path in zip(axes.flat, paths):
        image, info = load_spm(path, channel, flatten)

        # Colour range clipped to the 1st-99th percentile so a few spikes
        # don't wash out the contrast
        lo, hi = np.percentile(image, [1, 99])
        size_um = info["scan_size_nm"] / 1000
        im = ax.imshow(image, cmap=CONFIG["cmap"], vmin=lo, vmax=hi,
                       extent=[0, size_um, size_um, 0], interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=f"{info['channel']} ({info['unit']})")
        ax.set_title(f"{info['name']}\n{size_um:g} um, {info['shape'][1]} px", fontsize=9)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")

    # Hide empty panels on the last row
    for ax in axes.flat[len(paths):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
