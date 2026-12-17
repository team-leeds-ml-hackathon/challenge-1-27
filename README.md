# Challenge 1.27 — Trust the Fill

**Team Leeds** · ML for Microscopy Hackathon, 2026 · [MIT License](LICENSE)

Scanning microscopes lose data all the time: scan lines are skipped, scans stop
early, and tip changes or dirt leave holes. Our job is to fill those gaps in
real AFM, PFM, KPFM and STEM images **and say how sure we are about every
filled pixel**. A good method should know where it is guessing.

This repository contains our shared pipeline, classical and learned filling
methods, uncertainty (UQ) methods, training code, evaluation notebooks and the
analysis that compares every method.

- **Challenge brief:**
  [`supplied_materials/Introduction.md`](supplied_materials/Introduction.md)
- **Model weights:**
  [team-leeds-ml-hackathon/trustfill-unets](https://huggingface.co/team-leeds-ml-hackathon/trustfill-unets)
- **Main development notebook:**
  [`notebooks/01_dev_pipeline.ipynb`](notebooks/01_dev_pipeline.ipynb)
- **Comparison of every method:**
  [`notebooks/03_method_comparison.ipynb`](notebooks/03_method_comparison.ipynb)

## Contents

- [What we are doing](#what-we-are-doing)
- [Results at a glance](#results-at-a-glance)
- [Quick start](#quick-start)
- [How the pipeline fits together](#how-the-pipeline-fits-together)
- [Repository map](#repository-map)
- [Where to find what](#where-to-find-what)
- [Methods in the pipeline](#methods-in-the-pipeline)
- [Model weights](#model-weights)
- [Data, scoring and calibration](#data-scoring-and-calibration)
- [Notebooks](#notebooks)
- [Adding a method](#adding-a-method)
- [Team and contributions](#team-and-contributions)
- [License](#license)
- [Working agreements](#working-agreements)

## What we are doing

The challenge gives us 122 masked 256 × 256 images from five datasets:

| Dataset | Images | Modality |
|---|---:|---|
| `afm_height` | 21 | AFM height |
| `pfm_amplitude` | 21 | PFM amplitude |
| `topography` | 51 | AFM topography |
| `kpfm` | 10 | Kelvin probe force microscopy |
| `stem` | 19 | HAADF-STEM |

Each image has a mask and one of six missing-data patterns: `scan_lines`,
`random_lines`, `lakes`, `blobs`, `dropped_pixels` and `cutoff` (the scan
stopped early). For every image we return:

- a **mean** image that fills every missing pixel; and
- a **std** image, the per-pixel uncertainty of the fill.

Only the missing pixels are scored. Errors are normalised by each image's data
range, and the mask kinds count equally. The official scoring uses nine
metrics:

| Group | Metrics |
|---|---|
| Accuracy | `nrmse`, `nmae`, `psnr`, `ssim`, `pearson` |
| Uncertainty | `crps`, `calib_error`, `coverage_90` (aim for 0.90), `unc_err_corr` |

Our approach combines three families of methods:

1. **Classical reconstruction + UQ**: a deterministic fill (biharmonic,
   harmonic, kriging, Telea or Navier–Stokes) paired with an uncertainty
   estimator (baseline, distance, roughness or disagreement).
2. **Joint methods**: one model returns mean and std together, e.g. the
   Gaussian process (`gp`).
3. **Learned methods**: residual and direct U-Nets trained on real AFM scans,
   plus U-FRIN, an uncertainty-aware Fourier residual network. Their weights are
   on Hugging Face, not in Git.

Every UQ and joint method's std is calibrated by one scale per mask kind. The
calibration uses self-supervised holes, never the hidden test values. ML
methods apply their own saved std calibration. The scoring server is used only
to compare methods; its error maps contain ground truth and are **never** used
for training or tuning.

## Results at a glance

The saved topography comparison (32 methods, official server scores; see
[notebook 03](notebooks/03_method_comparison.ipynb) and
[`official_scores.csv`](notebooks/comparison_results/topography_2026-12-17/official_scores.csv))
gives:

- **Best 9-metric score:** `residual_learning_unet_synthetic_data`, 0.731
  (lower is better; 1.0 = `biharmonic+baseline`).
- **Best CRPS and best NRMSE (the "overall winner" in notebook 03):**
  `residual_learning_unet_150ep` (CRPS 0.0222, NRMSE 0.0419).
- **Mask-specific method (notebook 04):** a different model per mask kind, chosen
  from the saved run's uncertainty metrics. It keeps accuracy and structure
  within about 2 %, and changes calibration error from 0.090 to 0.067 and
  `coverage_90` from 0.882 to 0.913. The models were selected on the same saved
  scores, so this estimate is slightly optimistic.
- **Winner of each mask kind** (lowest mean rank over the nine metrics, every
  metric weighted equally):

| Mask kind | Winner |
|---|---|
| `scan_lines` | `gp` |
| `random_lines` | `residual_learning_unet_synthetic_data` |
| `lakes` | `residual_learning_unet_extra_data_avg` |
| `blobs` | `residual_learning_unet_synthetic_data` |
| `dropped_pixels` | `kriging+disagreement` |
| `cutoff` | `residual_learning_unet_150ep` |

Notebook 03 leaves kriging out of its narrative because it is essentially
Gaussian-process interpolation; the table above is from the full 32-method saved
run.

The residual U-Net family is strongest on the mean; the Gaussian process wins
scan lines and has the lowest calibration error; U-FRIN has the best
uncertainty-error correlation but the weakest mean among the learned models.
See [Methods in the pipeline](#methods-in-the-pipeline) for the method names and
[notebook 03](notebooks/03_method_comparison.ipynb) for the step-by-step
comparison.

## Quick start

One-time setup from the repository root:

```text
conda create -n hackathon-env -c conda-forge python=3.13
conda activate hackathon-env
pip install -r requirements.txt       # installs the trustfill package and dev tools
git config --unset core.hooksPath     # only if set earlier
pre-commit install
```

`requirements.txt` installs our code as the `trustfill` package in editable
mode (`pip install -e ".[dev]"`), so edits take effect without reinstalling.
All dependency versions are pinned in [`pyproject.toml`](pyproject.toml).

For the learned methods, install the heavy ML dependency and fetch the weights:

```text
pip install -r requirements-ml.txt
python -m trustfill.ml.download
```

`python -m trustfill.ml.download` copies any missing weight files from
[team-leeds-ml-hackathon/trustfill-unets](https://huggingface.co/team-leeds-ml-hackathon/trustfill-unets).
It leaves files that already exist alone. The main notebook downloads the
selected ML weights automatically; the command above is the manual equivalent.

After `pre-commit install`, a few quick checks run on every commit. If a check
modifies a file (for example, it clears notebook outputs), the commit stops:
run `git add` and commit again. That is normal. Run the tests with:

```text
pytest
```

## How the pipeline fits together

```text
masked image + mask
        │
        ├── reconstruction method ──────────────> mean
        │
        ├── UQ method (uses mean) ──────────────> raw std ──> calibration ──> std
        │
        └── joint / ML method ──────────────────> mean + std (already calibrated)
```

The shared code lives in [`src/trustfill/`](src/trustfill/). It defines the
method interface, runs methods over a whole dataset, checks every output,
applies calibration and talks to the scoring server. The detailed interface
reference is [`src/trustfill/README.md`](src/trustfill/README.md).

Every method has the same basic contract:

```python
# reconstruction
reconstruct(masked_image, mask, *, info) -> mean

# uncertainty
estimate_std(masked_image, mask, mean, *, info) -> std

# joint / trained / ML
predict(masked_image, mask, *, info) -> Prediction(mean, std)
```

The pipeline puts observed pixels back into `mean`, sets `std` to 0 at observed
pixels, and stops with an error if a fill is missing, non-finite or has
non-positive uncertainty.

## Repository map

```text
.
├── src/trustfill/          shared Python package: interfaces, pipeline, methods,
│                           calibration, scoring and analysis
├── notebooks/              shared notebooks (01–04) and saved comparison scores
├── experiments/            U-FRIN and space for future individual experiments
├── unet_implementations/   U-Net data pipeline, training, inference wrappers,
│                           calibration and comparison notebooks
├── supplied_materials/     organisers' challenge files — do not edit
├── tests/                  pytest suite for the package, methods and U-FRIN
├── notes/                  meeting notes and experiment records
├── data/                   downloaded datasets and training data (ignored by Git)
├── results/                predictions, checkpoints and score runs (ignored by Git)
├── pyproject.toml          package metadata and pinned dependencies
├── requirements.txt        core install (installs the package in editable mode)
├── requirements-ml.txt     ML extra (torch and the ML requirements)
├── environment-aire.yaml   conda environment for U-FRIN on the Aire GPU cluster
├── CLAUDE.md               team working agreements
└── README.md               this file
```

### `src/trustfill/` — shared package

| Path | What it does |
|---|---|
| [`src/trustfill/__init__.py`](src/trustfill/__init__.py) | The registries `RECONSTRUCTORS`, `UQ_METHODS`, `JOINT_METHODS`, `TRAINED_METHODS` and `ML_METHODS` |
| [`src/trustfill/interface.py`](src/trustfill/interface.py) | `ImageInfo`, `Prediction` and `Sample`: the data types every method uses |
| [`src/trustfill/pipeline.py`](src/trustfill/pipeline.py) | Pairs a reconstruction with a UQ method, runs a predictor over a dataset and checks the outputs |
| [`src/trustfill/data.py`](src/trustfill/data.py) | Loads and validates the local masked datasets in `data/` |
| [`src/trustfill/scoring.py`](src/trustfill/scoring.py) | Downloads datasets, submits predictions and saves results |
| [`src/trustfill/local_scoring.py`](src/trustfill/local_scoring.py) | Scores a method locally on self-supervised samples; no server and no hidden truth |
| [`src/trustfill/reconstruct/`](src/trustfill/reconstruct/) | Reconstruction methods and `template_reconstruct.py` |
| [`src/trustfill/uq/`](src/trustfill/uq/) | Uncertainty methods and `template_uq.py` |
| [`src/trustfill/joint/`](src/trustfill/joint/) | Joint methods (`gp.py`) and the joint/trained templates |
| [`src/trustfill/ml/`](src/trustfill/ml/) | Pre-trained methods: U-Net wrappers, U-FRIN wrapper, weight downloader, `template_ml.py` |
| [`src/trustfill/calibration/`](src/trustfill/calibration/) | Self-supervised calibration, the fitting script and `calibration_params.json` |
| [`src/trustfill/analysis/`](src/trustfill/analysis/) | Server runner, local check, tables and plots for notebooks 03 and 04 |
| [`src/trustfill/_vendor/`](src/trustfill/_vendor/) | Exact copy of the organisers' scoring client — do not edit |
| [`src/trustfill/README.md`](src/trustfill/README.md) | The full method interface, calibration and analysis reference |

### `unet_implementations/` — U-Net training and inference

This folder holds the residual and direct U-Net work. The residual network
learns a correction on top of a biharmonic pre-fill; the direct network
predicts the image directly and is kept for comparison.

| Path | What it does |
|---|---|
| [`unet_implementations/README.md`](unet_implementations/README.md) | The U-Net data pipeline, training recipe, model table and datasets |
| [`unet_implementations/run_unet_training.py`](unet_implementations/run_unet_training.py) | Training entry point and configuration |
| [`unet_implementations/unet_model.py`](unet_implementations/unet_model.py) | The UNet, the CRPS loss and model loading |
| [`unet_implementations/data.py`](unet_implementations/data.py) | Scan loading, levelling and biharmonic pre-fill helpers |
| [`unet_implementations/masks.py`](unet_implementations/masks.py) | Random masks of the six challenge mask types |
| [`unet_implementations/training_samples.py`](unet_implementations/training_samples.py) | Flips, crops, scaling, masking and pre-fill for training samples |
| [`unet_implementations/metrics.py`](unet_implementations/metrics.py) | The nine challenge metrics and the average-score helper |
| [`unet_implementations/unet_runner.py`](unet_implementations/unet_runner.py) | Shared inference used by the per-model wrapper `.py` files |
| [`unet_implementations/models/`](unet_implementations/models/) | One folder per model with `calibration.json`; `model.pt` is downloaded from Hugging Face |
| [`unet_implementations/pipeline.ipynb`](unet_implementations/pipeline.ipynb) | The whole U-Net pipeline, step by step, with plots |
| [`unet_implementations/compare_unets.ipynb`](unet_implementations/compare_unets.ipynb) | Residual vs direct comparison on the validation scans |

### `experiments/` — U-FRIN and future experiments

| Path | What it does |
|---|---|
| [`experiments/ufrin/`](experiments/ufrin/) | U-FRIN: Fourier residual model, losses, training, prediction, evaluation, reliability analysis and Aire runbook |

The U-FRIN code is documented in
[`experiments/ufrin/README.md`](experiments/ufrin/README.md). Its default
pre-trained run is `results/ufrin/cpu_seed0/`, downloaded from Hugging Face.
The folder is kept for individual experiments (`experiments/<name>/`), as set
out in [`CLAUDE.md`](CLAUDE.md); U-FRIN is currently the only one present.

### Other folders

| Path | What it does |
|---|---|
| [`notebooks/`](notebooks/) | Shared notebooks; `comparison_results/` stores the saved scores used by notebook 03 |
| [`supplied_materials/`](supplied_materials/) | The organisers' brief, example notebook, mask image and scoring client — do not edit |
| [`tests/`](tests/) | `pytest` checks for methods, the pipeline, scoring, calibration, the weight downloader and U-FRIN |
| [`notes/`](notes/) | Meeting notes and experiment records |
| `data/` | Local data only: `afm_height.npz`, `pfm_amplitude.npz`, `topography.npz`, `kpfm.npz`, `stem.npz`, manifests and training data |
| `results/` | Local outputs only: run folders, checkpoints, predictions, score tables and error maps |

`data/` and `results/` are ignored by Git. Do not commit datasets, model
weights, checkpoints or error maps.

## Where to find what

| I want to... | Go to... |
|---|---|
| Understand the challenge | [`supplied_materials/Introduction.md`](supplied_materials/Introduction.md) and [`supplied_materials/1.27_README.md`](supplied_materials/1.27_README.md) |
| Run a method end to end | [`notebooks/01_dev_pipeline.ipynb`](notebooks/01_dev_pipeline.ipynb) |
| See how we got to our methods (classical vs Gaussian process, then the U-Nets) | [`notebooks/03_method_comparison.ipynb`](notebooks/03_method_comparison.ipynb) |
| Compare the mask-specific method with the best single model | [`notebooks/04_mask_specific_vs_best.ipynb`](notebooks/04_mask_specific_vs_best.ipynb) |
| Inspect the Gaussian process | [`notebooks/02_gp_analysis.ipynb`](notebooks/02_gp_analysis.ipynb) and [`src/trustfill/joint/gp.py`](src/trustfill/joint/gp.py) |
| Add a reconstruction method | Copy [`src/trustfill/reconstruct/template_reconstruct.py`](src/trustfill/reconstruct/template_reconstruct.py), then register it in [`src/trustfill/__init__.py`](src/trustfill/__init__.py) |
| Add an uncertainty method | Copy [`src/trustfill/uq/template_uq.py`](src/trustfill/uq/template_uq.py) and register it |
| Add a joint or trained method | Copy [`src/trustfill/joint/template_joint.py`](src/trustfill/joint/template_joint.py) or [`src/trustfill/joint/template_trained.py`](src/trustfill/joint/template_trained.py) and register it |
| Add a pre-trained model | Copy [`src/trustfill/ml/template_ml.py`](src/trustfill/ml/template_ml.py), register it and call `python -m trustfill.ml.download` |
| Understand the method interface and output checks | [`src/trustfill/interface.py`](src/trustfill/interface.py), [`src/trustfill/pipeline.py`](src/trustfill/pipeline.py) and [`src/trustfill/README.md`](src/trustfill/README.md) |
| Calibrate a method | [`src/trustfill/calibration/calibrate.py`](src/trustfill/calibration/calibrate.py); scales live in [`src/trustfill/calibration/calibration_params.json`](src/trustfill/calibration/calibration_params.json) |
| Run a local self-supervised check | [`src/trustfill/local_scoring.py`](src/trustfill/local_scoring.py) or `python -m trustfill.analysis.runner --local-check` |
| Run and score a list of models | [`src/trustfill/analysis/runner.py`](src/trustfill/analysis/runner.py) |
| Make plots and tables | [`src/trustfill/analysis/plots.py`](src/trustfill/analysis/plots.py) and [`src/trustfill/analysis/tables.py`](src/trustfill/analysis/tables.py) |
| Train or inspect a U-Net | [`unet_implementations/README.md`](unet_implementations/README.md), [`unet_implementations/run_unet_training.py`](unet_implementations/run_unet_training.py) and [`unet_implementations/pipeline.ipynb`](unet_implementations/pipeline.ipynb) |
| Train or inspect U-FRIN | [`experiments/ufrin/README.md`](experiments/ufrin/README.md), [`experiments/ufrin/train.py`](experiments/ufrin/train.py) and [`experiments/ufrin/model.py`](experiments/ufrin/model.py) |
| Find the model weights | [Hugging Face: team-leeds-ml-hackathon/trustfill-unets](https://huggingface.co/team-leeds-ml-hackathon/trustfill-unets) or [`src/trustfill/ml/download.py`](src/trustfill/ml/download.py) |
| Check the code before a PR | `pytest`; the suite lives in [`tests/`](tests/) |

## Methods in the pipeline

Method IDs are the names used in the notebooks, the runner and the analysis
tables.

### Reconstruction

| ID | What it does |
|---|---|
| `biharmonic` | Biharmonic inpainting; the main classical reference fill |
| `harmonic` | Laplace/harmonic fill |
| `kriging` | Local Gaussian-process (Matern-3/2) fill |
| `telea` | OpenCV Telea fast-marching inpainting |
| `navier_stokes` | OpenCV Navier–Stokes inpainting |

### Uncertainty (UQ)

| ID | What it does |
|---|---|
| `baseline` | The observed-pixel std at every missing pixel; the calibrated reference to beat |
| `distance` | Uncertainty grows with distance from the nearest observed pixel |
| `roughness` | Uncertainty follows visible texture and the local reconstruction slope |
| `disagreement` | Uncertainty comes from disagreement between several deterministic fills |

### Joint

| ID | What it does |
|---|---|
| `gp` | Gaussian process returning mean and std from one solve. Slow: about 10 s per image |

### ML (pre-trained, weights not in Git)

| ID | What it does |
|---|---|
| `ufrin` | U-FRIN, the uncertainty-aware Fourier residual network |
| `residual_learning_unet_crps` | Residual U-Net chosen on CRPS |
| `residual_learning_unet_avg` | The same residual U-Net, std scale chosen on the nine-metric average |
| `residual_learning_unet_150ep` | Residual U-Net trained for 150 epochs |
| `residual_learning_unet_150ep_avg` | 150-epoch U-Net, std scale chosen on the nine-metric average |
| `residual_learning_unet_extra_data` | Residual U-Net with extra thin-film AFM scans |
| `residual_learning_unet_extra_data_avg` | Extra-data U-Net, std scale chosen on the nine-metric average |
| `residual_learning_unet_synthetic_data` | Residual U-Net with synthetic AFM images |
| `residual_learning_unet_synthetic_data_avg` | Synthetic-data U-Net, std scale chosen on the nine-metric average |
| `direct_unet_crps` | Direct U-Net (mean predicted directly), chosen on CRPS |
| `direct_unet_avg` | Direct U-Net, chosen on the nine-metric average |
| `mask_specific` | A different model per mask kind: `gp` for `scan_lines` and `dropped_pixels`, selected residual U-Nets for the other four (notebook 04) |

**U-FRIN's current status.** In the saved topography comparison, U-FRIN has the
best `unc_err_corr` and second-best `calib_error`, but it is the weakest learned
model on every accuracy metric and on CRPS. Its error is concentrated in cutoff
and lake gaps. A major caveat is that U-FRIN is trained only on external AFM
data, while the residual U-Nets also train on the 51 challenge topography
images; this is not a like-for-like comparison. The full failure analysis and
next steps are in [`experiments/ufrin/README.md`](experiments/ufrin/README.md#results-limitations-and-next-steps).
Until the mean improves, U-FRIN is retained as an experimental and
uncertainty-analysis method rather than the primary fill.

The two direct U-Nets are comparison models and are registered in the pipeline.
The Hugging Face repository currently holds the eight residual U-Net
checkpoints and U-FRIN; the direct models' weights are not on the hub, so train
one locally with [`unet_implementations/run_unet_training.py`](unet_implementations/run_unet_training.py)
(`CONFIG["residual"] = False`) if you want to run it. The tests skip a
pre-trained method whose files are missing; the notebook downloads any missing
weights for the methods you select. The wrapper files live in
[`src/trustfill/ml/`](src/trustfill/ml/), and the training code lives in
[`unet_implementations/`](unet_implementations/) and
[`experiments/ufrin/`](experiments/ufrin/).

## Model weights

The weights are kept out of Git. They are public on Hugging Face (CC BY 4.0):

**<https://huggingface.co/team-leeds-ml-hackathon/trustfill-unets>**

The repository contains:

- eight residual U-Net checkpoints (`model.pt` plus `calibration.json` in the
  hub folders);
- U-FRIN's `best.pt`, `run_config.json` and `target_calibration.json`.

Downloading is handled by [`src/trustfill/ml/download.py`](src/trustfill/ml/download.py):

```text
python -m trustfill.ml.download
```

It writes U-Net weights to
`unet_implementations/models/<model-name>/model.pt` and U-FRIN files to
`results/ufrin/cpu_seed0/`. Existing files are left alone. The U-Net
`calibration.json` files are already tracked in Git; only `model.pt` is
downloaded. Use `UFRIN_RUN_DIR` to point the U-FRIN wrapper at another run
directory.

The U-Net training and data details, including the datasets and the
residual/direct comparison, are in
[`unet_implementations/README.md`](unet_implementations/README.md). U-FRIN's
data sources, Aire runbook, hard-mask fine-tune and directional benchmark are
in [`experiments/ufrin/README.md`](experiments/ufrin/README.md).

## Data, scoring and calibration

The challenge data is downloaded into `data/` the first time it is needed.
The package reads datasets by their official names through
[`src/trustfill/data.py`](src/trustfill/data.py); the expected files are
`<dataset>.npz` and `<dataset>_manifest.json`. Training data and raw scans also
stay under `data/` and are not committed.

The main notebook runs methods locally and scores them on self-supervised
holes first. After that, the official scoring is opt-in: set `SUBMIT = True`
in notebook 01 and choose the methods in `SUBMIT_METHODS`. Results are written
to `results/<timestamp>/`.

How calibration works:

- Self-supervised samples hide extra visible pixels with an official mask from
  another image of the same dataset.
- Each UQ or joint method's std is multiplied by one scale per mask kind,
  fitted by Gaussian maximum likelihood.
- The scales and the datasets, seed and date used are stored in
  [`src/trustfill/calibration/calibration_params.json`](src/trustfill/calibration/calibration_params.json).
- `baseline` is calibrated too, so it is the calibrated reference.
- ML methods ship their own std scaling and are skipped by the team
  calibration.
- The calibration script stops if a required dataset is missing. It never uses
  the hidden test values.

Recalibrate after changing a method or the data:

```text
python -m trustfill.calibration.calibrate                        # all registered UQ and joint methods
python -m trustfill.calibration.calibrate --uq distance --joint  # just one
python -m trustfill.calibration.calibrate --joint               # all UQ methods, skip the GP
python -m trustfill.calibration.calibrate --uq --joint gp        # just the GP (about 70 minutes)
```

The scoring server is for evaluation only. **Never train or tune on error maps
from the server**: they contain ground truth. Use the local self-supervised
check to compare methods while developing.

## Notebooks

| Notebook | Use it to... |
|---|---|
| [`01_dev_pipeline.ipynb`](notebooks/01_dev_pipeline.ipynb) | Choose methods, run them on a dataset, run the local check and optionally submit to the official server |
| [`02_gp_analysis.ipynb`](notebooks/02_gp_analysis.ipynb) | Explore the Gaussian process, its scores per mask kind and example fills |
| [`03_method_comparison.ipynb`](notebooks/03_method_comparison.ipynb) | Part 1: the classical methods vs the Gaussian process; Part 2: the U-Nets, one design choice at a time; loads saved scores by default |
| [`04_mask_specific_vs_best.ipynb`](notebooks/04_mask_specific_vs_best.ipynb) | Compare the mask-specific method (a different model per mask kind) with the best single model |
| [`unet_implementations/pipeline.ipynb`](unet_implementations/pipeline.ipynb) | See the U-Net data and training pipeline with plots |
| [`unet_implementations/compare_unets.ipynb`](unet_implementations/compare_unets.ipynb) | Compare residual and direct U-Nets |
| [`supplied_materials/inpainting_scan_prediction.ipynb`](supplied_materials/inpainting_scan_prediction.ipynb) | The organisers' example notebook (reference only; do not edit) |

Notebook 03 loads the saved topography scores in
[`notebooks/comparison_results/`](notebooks/comparison_results/) and therefore
runs without the server. To rerun every method and regenerate the comparison:

```text
python -m trustfill.analysis.runner --all --maps 1 --local-check
```

To compare a shortlist on all nine metrics, run the same loop as a script:

```text
python -m trustfill.analysis.runner --models biharmonic+baseline --all-ml
```

Useful options are `--datasets`, `--all-pairs`, `--all-joint`, `--all-ml`,
`--no-calibration`, `--no-submit`, `--maps N` (0–3), `--resume` and
`--local-check`. `--maps N` asks the server for error-map rows; **look at
those maps, never train or tune on them, and never commit them**.

## Adding a method

1. Copy the matching template in [`src/trustfill/`](src/trustfill/):
   `reconstruct/template_reconstruct.py`, `uq/template_uq.py`,
   `joint/template_joint.py`, `joint/template_trained.py` or
   `ml/template_ml.py`.
2. Fill in the function or class, keeping the input/output contract above.
3. Register it in [`src/trustfill/__init__.py`](src/trustfill/__init__.py).
4. Run `pytest`.
5. Select the new method in the notebook and, if it is a UQ or joint method,
   recalibrate it.

The full interface, rules, calibration details and analysis commands are in
[`src/trustfill/README.md`](src/trustfill/README.md).

## Team and contributions

**Team Leeds** (the whole team) — shared pipeline, calibration, evaluation,
notebooks and documentation.

- **Luke Thomas** ([@Luke-R-Thomas](https://github.com/Luke-R-Thomas)) —
  residual U-Net, training code and report.
- **Daniel Eddie Rollins** ([@derollins](https://github.com/derollins)) —
  retrained models and team lead.
- **Priyanga Gnanasekar**
  ([@priyangagnanasekar7-pri](https://github.com/priyangagnanasekar7-pri)) —
  synthetic AFM data.
- **Yueqi Wang** ([@Wang-1971](https://github.com/Wang-1971)) — U-FRIN and
  classical methods.
- **Mounika Packirisamy**
  ([@Mounika-Packirisamy](https://github.com/Mounika-Packirisamy)) — harmonic,
  kriging and OpenCV (Telea / Navier–Stokes) reconstructors in
  [`src/trustfill/reconstruct/`](src/trustfill/reconstruct/).

## License

The Team Leeds code and documentation in this repository are released under the
[MIT License](LICENSE). The challenge materials in
[`supplied_materials/`](supplied_materials/) come from the organisers'
MIT-licensed challenge repository. The trained model weights are distributed
separately on Hugging Face under CC BY 4.0.

## Working agreements

- Work on a branch and open a PR into `main`; never commit to `main`.
- Shared code ([`src/trustfill/`](src/trustfill/) and
  [`notebooks/`](notebooks/)) changes through a reviewed PR. Personal work goes
  in [`experiments/<name>/`](experiments/); do not edit other people's
  experiment folders.
- Never commit `data/`, `results/`, `.env`, API keys, model weights or
  checkpoints.
- Never edit [`supplied_materials/`](supplied_materials/) or
  [`src/trustfill/_vendor/`](src/trustfill/_vendor/). The vendor copy is checked
  by [`tests/test_vendor.py`](tests/test_vendor.py).
- The scoring server is for evaluation only; tune locally with
  self-supervised checks.
- Use Windows-safe file and folder names (no `: ? * < > | "` and no trailing
  spaces or dots).
- Run code before claiming it works. Explain changes in plain language; not
  everyone on the team codes.
- If a pre-commit hook fails, fix the cause; never bypass it with
  `--no-verify`.

More detail is in [`CLAUDE.md`](CLAUDE.md).
