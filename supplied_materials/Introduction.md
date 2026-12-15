# Trust the Fill: Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images

*Challenge 1.27 — detailed guide. The short summary is in [`1.27_README.md`](1.27_README.md).*

**Reconstruct the missing parts of AFM, PFM, KPFM and STEM images — and say how sure you are. A scoring server with the hidden ground truth gives you metrics and error maps.**

## How 1.27 differs from 1.2

Challenge 1.2 (*Fill the Gaps*, Zahra Ayar Dulabi) and 1.27 both deal with missing data in microscopy images, from different angles:

| | 1.2 Fill the Gaps | 1.27 Trust the Fill |
|---|---|---|
| samples | live biological cells (SICM) that change from frame to frame | materials: ferroelectric films and crystals, functional thin films, graphene |
| instruments | SICM | AFM, PFM, KPFM and HAADF-STEM, from UTK and the Kalinin group |
| scoring | local evaluation script in the starter kit | **hidden ground truth** on a scoring server that returns metrics and error maps |
| emphasis | reconstruction and frame-to-frame scan prediction | **calibrated uncertainty**: how much each filled pixel can be trusted |

## The challenge

Scanning probe microscopes build an image one line at a time, and lose data all the time: lines are skipped to scan faster, scans stop early, and tip changes or dirt leave holes. If we can fill in the missing data *and* know how much to trust the fill, we can scan faster and rescue damaged measurements.

There are five datasets of real microscope images — **AFM height** and **PFM amplitude** of ferroelectric films and ceramics, **AFM topography** of thin films, **KPFM surface potential** of organic/perovskite films, and **HAADF-STEM** of graphene and an ordered structure. Choose one (or several). You receive its images with parts removed, together with a mask that marks which pixels are missing. Your task is to build a method that:

- reconstructs the missing regions,
- predicts the continuation of an incomplete scan (the `cutoff` images),
- gives a per-pixel **uncertainty** (or several plausible reconstructions), and
- works across all six types of missing data.

Predictions should be physically plausible: domain walls stay sharp in PFM, grains keep their shape in topography, the lattice stays periodic in STEM. A good method knows where it is guessing.

Any approach is welcome: classical interpolation, Gaussian processes, compressed sensing, diffusion or other generative models, physics-informed priors.

## Expected output

For every image of your dataset, a **mean** image and a **std** image (per-pixel uncertainty), both the same shape as the image. If your method produces samples, report their mean and standard deviation.

## The data

| dataset | name in code | what it is |
|---|---|---|
| AFM height | `"afm_height"` | height (nm) of ferroelectric films and ceramics (PbTiO₃, PZT, PMN-PT, PLZT, BiFeO₃, PTKTO); 21 images |
| PFM amplitude | `"pfm_amplitude"` | piezoresponse amplitude of the same samples: domains and domain walls; 21 images |
| AFM topography | `"topography"` | height (nm) of thin films: a combinatorial film, SAM-treated perovskite films, YSZ; 51 images |
| KPFM | `"kpfm"` | surface potential (V) of organic/perovskite films under light and in the dark; 10 images |
| HAADF-STEM | `"stem"` | graphene and an ordered (moiré-like) structure, atomic resolution; 19 images |

All images are 256 × 256 px. AFM, PFM and KPFM images are levelled (plane, then per-line median) and their rows are scan lines.

The notebook shows **one complete example image per dataset**; these examples are not part of the challenge set. After you choose a dataset, the scoring server sends you its **masked images only** — the complete images (ground truth) never leave the server. For each image you get `masked` (missing pixels are `NaN`) and `mask` (`True` = missing), plus a manifest with its `mask_kind` and `missing_fraction`.

Every image has **one** type of missing data:

![Mask types](assets/mask_types.png)

| mask kind | what it imitates |
|---|---|
| `scan_lines` | skipped scan lines (fast imaging) |
| `random_lines` | thin streaks in random directions |
| `lakes` | large irregular regions lost |
| `blobs` | many small round holes (dirt, dead-pixel clusters) |
| `dropped_pixels` | individual random pixels lost |
| `cutoff` | the scan stopped early — predict the rest of the scan |

## What is expected?

- **A reconstruction with uncertainty** (mean + std) for every image of your dataset(s), checked on the scoring server.
- **A short write-up** of your method: what prior or model it uses, why it is physically reasonable, and where it fails (which mask types).
- **A check on your uncertainty.** The scoring rewards calibrated uncertainty, and the error maps show where your std is too small or too large.

## Scoring

`scoring_client.py` sends only your predicted values at the missing pixels to the scoring server:

```python
scores = ch.check(predictions, dataset)
```

Check as often as you like; there is no limit. Every image of the dataset is scored each time, and the results come back only to you:

- **metrics**, overall and per mask type, and
- an **error map**: one row per mask type, with columns masked input · ground truth · your reconstruction · |error| · your std · |error| / std. Values of |error| / std well above 2 mean your uncertainty is over-confident.

Only missing pixels are scored. Errors are divided by the data range of each true image (max − min), so the datasets are comparable. Scores are averaged per mask type, then over mask types, so every mask type counts equally.

| group | metric | meaning | better |
|---|---|---|---|
| Accuracy | `nrmse` | RMSE / data range | lower |
| | `nmae` | MAE / data range | lower |
| | `psnr` | peak signal-to-noise ratio (dB) | higher |
| Structure | `ssim` | structural similarity, averaged over missing pixels | higher |
| | `pearson` | correlation of your values with the true ones | higher |
| Uncertainty | `crps` | continuous ranked probability score / data range — accuracy *and* uncertainty in one number | lower |
| | `calib_error` | mean gap between actual and stated coverage at 50, 80, 90 and 95 % | lower |
| | `coverage_90` | share of pixels where the truth is within ±1.645 × std | closest to 0.90 |
| | `unc_err_corr` | does your std grow where your error grows? | higher |

The metrics look at different qualities: a method can be accurate but over-confident, or well calibrated but blurry. Use them together, with the error maps, to see where your method works and where it fails.

## References

- AFM height and PFM amplitude: example scans of the DTMicroscope digital-twin microscope, Kalinin group, University of Tennessee ([pycroscopy/DTMicroscope](https://github.com/pycroscopy/DTMicroscope)).
- AFM topography: combinatorial thin film imaged by Richard (Yu) Liu and Aditya Raghavan (University of Tennessee, Knoxville).
- PFM of PLZT and BiFeO₃ ceramics and PTKTO, shared by Boris Slautin (University of Tennessee, Knoxville).
- KPFM and topography of organic/perovskite films and YSZ: Newsha Javanmardi (University of Tennessee, Knoxville).
- HAADF-STEM of graphene and the ordered structure: Austin Houston (University of Tennessee, Knoxville), as used in CAMM Hackathon #10.
- Masking functions adapted from the CAMM Hackathon #10 image-restoration notebook.

## What's in this folder

```
1.27_Trust the Fill: Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images/
├── 1.27_README.md                    short summary of the challenge
├── Introduction.md                   this file: data, mask types and scoring in detail
├── inpainting_scan_prediction.ipynb  start here: see the data, download it, run a first check
├── scoring_client.py                 talks to the scoring server (downloaded by the notebook)
└── assets/mask_types.png             the six mask types
```

## Getting started

Open `inpainting_scan_prediction.ipynb` (locally or in Google Colab). It shows the datasets, lets you choose one, downloads its masked images, shows them all, and runs a first scoring call.

The scoring server runs on Hugging Face: [adityaraghavan98/mic-hackathon-1.27-scoring](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring).

## Contacts

Aditya Raghavan (araghav4@vols.utk.edu)
