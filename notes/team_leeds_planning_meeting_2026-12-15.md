# Team Leeds: planning meeting, 15 Dec 2026

Whiteboard notes from our first planning meeting for the ML for Microscopy hackathon.

**Challenge:** [1.27 Trust the Fill: Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images)

## Goal
Output a filled AFM image for each mask type, and:
- give the filling uncertainty for each pixel;
- make sure accuracy, structure and uncertainty are considered for each mask type;
- provide a user interface for calling the method;
- deliver a clean GitHub repo, a video and a report.

## Technical

### Questions to answer
1. Which fill methods?
2. What training data?

### Pipeline
1. **Identify the mask**
2. **Call the fill method(s)** and **calculate the uncertainty** - ensure morphology is considered
3. **Quality assessment:** send to the scoring server and receive a score

### Approach
- **Prioritise uncertainty, then improve the results.**
- Start with a **classical baseline** to compare.

## Presentation

**Principle: everything in the report is backed up by a notebook.**

### GitHub
- Scripts for the methods
- Development notebook
- Demo notebook
- Uncertainty analysis notebook

### Video
- Explain the method
- Demo

### Report
- Based on the notebook results
- Where the model fails

## Challenge summary
From the challenge README and `Introduction.md`:

- **Data:** 122 single-channel 256×256 images in five datasets.

  | Dataset | Images |
  |---|---|
  | `afm_height` | 21 |
  | `pfm_amplitude` | 21 |
  | `topography` | 51 |
  | `kpfm` | 10 |
  | `stem` | 19 |

  - Get them with `get_data(dataset)` in `scoring_client.py`.
  - Each image has `masked` (missing pixels are NaN) and `mask` (True = missing).
  - The manifest gives `mask_kind` and `missing_fraction`.
- **Mask types:** `scan_lines`, `random_lines`, `lakes`, `blobs`, `dropped_pixels`, `cutoff` (the scan stopped early; predict the rest).
- **Submission:**
  - format: `{image_id: {"mean": 2D array, "std": 2D array}}` for every image in the dataset;
  - values must be finite, and `std` must be ≥ 0;
  - score it with `ch.check(predictions, dataset)`;
  - checks are unlimited.
- **Scoring:**
  - only missing pixels are scored;
  - errors are divided by each image's data range;
  - each mask type counts equally.

  | Measures | Metrics |
  |---|---|
  | Accuracy | `nrmse`, `nmae`, `psnr`, `ssim`, `pearson` |
  | Uncertainty | `crps`, `calib_error`, `coverage_90` (aim 0.90), `unc_err_corr` |

  An error map is returned for each mask type. If |error|/std is well above 2, the uncertainty is over-confident.
