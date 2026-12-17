"""Generate synthetic masked topography data in the Trust the Fill format.

Output (in --out, default ./data_synth):
  topography.npz                 <id>__masked (float32, NaN where missing), <id>__mask (bool, True = missing)
  topography_manifest.json       {id: {id, dataset, mask_kind, shape, missing_fraction}}
  topography_truth.npz           <id> -> full ground-truth image (float32). NOT part of the official format.

The files keep the dataset name "topography" so trustfill's loader accepts them.
Point the notebook at the folder with:  data, manifest = load_dataset(DATASET, data_dir=Path("data_synth"))

Usage:
  python make_synthetic_topography.py --n 200 --seed 0 --out data_synth
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MASK_KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]
SHAPE = (256, 256)


# ----------------------------------------------------------------- surfaces
def grf(rng, shape, corr_len, power=3.0):
    """Smooth Gaussian random field with ~unit std (isotropic power-law spectrum)."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.sqrt(kx**2 + ky**2)
    k0 = 1.0 / corr_len
    amp = 1.0 / (1.0 + (k / k0) ** 2) ** (power / 2)
    amp[0, 0] = 0.0
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * amp).real
    return field / field.std()


def make_surface(rng, shape=SHAPE):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    amp = rng.uniform(2.0, 8.0)
    img = amp * grf(rng, shape, corr_len=rng.uniform(8, 40), power=rng.uniform(2.0, 4.0))
    img += rng.uniform(0.1, 0.8) * rng.uniform(0.3, 1.5) * grf(rng, shape, corr_len=rng.uniform(2, 5), power=2.0)

    # plane tilt (typical of uncorrected AFM scans)
    img += rng.uniform(-8, 8) * (xx / w - 0.5) + rng.uniform(-8, 8) * (yy / h - 0.5)

    # terraces / steps (optional)
    if rng.random() < 0.5:
        theta = rng.uniform(0, np.pi)
        coord = (xx - w / 2) * np.cos(theta) + (yy - h / 2) * np.sin(theta)
        for _ in range(rng.integers(1, 4)):
            pos = rng.uniform(-w / 3, w / 3)
            img += rng.uniform(-6, 6) / (1 + np.exp(-(coord - pos) / rng.uniform(0.8, 3)))

    # particles / bumps (optional)
    if rng.random() < 0.6:
        for _ in range(rng.integers(3, 30)):
            cy, cx = rng.uniform(0, h), rng.uniform(0, w)
            s = rng.uniform(1.5, 6)
            img += rng.uniform(-6, 12) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s**2))

    # scan-line offsets + white noise
    img += rng.normal(0, rng.uniform(0.0, 0.4), size=(h, 1))
    img += rng.normal(0, rng.uniform(0.05, 0.3), size=shape)
    return (img - img.mean()).astype(np.float32)


# -------------------------------------------------------------------- masks
# True = missing. Shapes/fractions are modelled on the manifest of the real data
# (scan_lines 0.5, dropped_pixels ~0.30, cutoff 77/256 rows, others a few percent).
def mask_scan_lines(rng, shape):
    m = np.zeros(shape, bool)
    m[rng.choice(shape[0], shape[0] // 2, replace=False), :] = True
    return m


def mask_random_lines(rng, shape):
    h, w = shape
    m = np.zeros(shape, bool)
    target = rng.uniform(0.03, 0.12)
    yy, xx = np.mgrid[0:h, 0:w]
    while m.mean() < target:
        theta = rng.uniform(0, np.pi)
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        dist = np.abs((xx - cx) * np.sin(theta) - (yy - cy) * np.cos(theta))
        m |= dist < rng.uniform(0.7, 2.0)
    return m


def _smooth_threshold(rng, shape, corr_len, fraction):
    f = grf(rng, shape, corr_len, power=3.0)
    return f > np.quantile(f, 1 - fraction)


def mask_lakes(rng, shape):
    return _smooth_threshold(rng, shape, rng.uniform(6, 14), rng.uniform(0.015, 0.06))


def mask_blobs(rng, shape):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros(shape, bool)
    target = rng.uniform(0.01, 0.05)
    while m.mean() < target:
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(4, 14), rng.uniform(4, 14)
        m |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    return m


def mask_dropped_pixels(rng, shape):
    return rng.random(shape) < 0.30


def mask_cutoff(rng, shape):
    m = np.zeros(shape, bool)
    m[shape[0] - 77 :, :] = True  # last 77 rows, 77/256 = 0.3008 as in the real manifest
    return m


MASKERS = {
    "scan_lines": mask_scan_lines,
    "random_lines": mask_random_lines,
    "lakes": mask_lakes,
    "blobs": mask_blobs,
    "dropped_pixels": mask_dropped_pixels,
    "cutoff": mask_cutoff,
}


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data_synth"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    arrays, truth, manifest = {}, {}, {}
    for i in range(args.n):
        rng = np.random.default_rng([args.seed, i])
        image_id = f"topography_{i:04d}"
        kind = MASK_KINDS[i % len(MASK_KINDS)]  # same cycling order as the real manifest
        full = make_surface(rng)
        mask = MASKERS[kind](rng, SHAPE)
        if mask.all() or not mask.any():
            raise RuntimeError(f"degenerate mask for {image_id}")
        masked = full.copy()
        masked[mask] = np.nan

        arrays[f"{image_id}__masked"] = masked
        arrays[f"{image_id}__mask"] = mask
        truth[image_id] = full
        manifest[image_id] = {
            "id": image_id,
            "dataset": "topography",
            "mask_kind": kind,
            "shape": list(SHAPE),
            "missing_fraction": round(float(mask.mean()), 4),
        }

    np.savez(args.out / "topography.npz", **arrays)
    np.savez(args.out / "topography_truth.npz", **truth)
   (args.out / "topography_manifest.json").write_text(json.dumps(list(manifest.values()), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.n} images to {args.out.resolve()}")


if __name__ == "__main__":
    main()
