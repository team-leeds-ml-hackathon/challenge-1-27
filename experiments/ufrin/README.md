# U-FRIN for AFM inpainting

U-FRIN is the third, complementary inpainting model: an
uncertainty-aware Fourier residual inpainting network. It targets the
`lakes` and `cutoff` weaknesses of a Gaussian process and a local residual
U-Net by adding a global FFT path, mask-kind conditioning, and an explicit
Gaussian predictive distribution.

The training data are external AFM height maps (afMLevel and Rajan2025-TiSe2).
The `afm_height` and `topography` challenge images are used for self-supervised
evaluation, not phase-1 training.

### Training data sources and licences

- **afMLevel**: [afMLevel dataset](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data)
  (training/levelled split), [code](https://github.com/mayatek1/afMLevel),
  [dataset DOI](https://doi.org/10.57967/hf/11026). The dataset is released
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the
  afMLevel code is BSD-3-Clause.
- **Rajan2025-TiSe2**: *Substrate pre-sputtering for layer-by-layer van der
  Waals epitaxy of 2D materials* (University of St Andrews, 2025),
  [dataset DOI](https://doi.org/10.17630/77f4c81e-a814-46a5-9623-241873b4c603),
  [paper DOI](https://doi.org/10.1063/5.0283971). The dataset is released under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Files

- `data.py` — external manifest loading, parent/duplicate grouping, official
  mask templates, robust normalisation, target self-supervised samples.
- `model.py` — coarse fill, FFC, U-FRIN network, and ablation switches.
- `losses.py` — masked beta-NLL plus Charbonnier term.
- `train.py` — training CLI, external validation, checkpointing.
- `predict.py` — loads `best.pt` and exposes the team's
  `predictor(masked_image, mask, *, info) -> Prediction` interface.
- `evaluate.py` — raw and two-fold self-supervised metrics; fits and saves the
  per-mask-kind std calibration.

External data, checkpoints and result files are ignored by Git and must not be
committed.

## Local checks (CPU)

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_ufrin_*.py" -v
python -m experiments.ufrin.train --help
```

The test files accept `UFRIN_TEST_TMP` if Python's default temporary directory
is not writable. If needed:

```powershell
$env:UFRIN_TEST_TMP = "tmp\ufrin_test"
```

A small real-data CPU smoke run, without target evaluation:

```powershell
python -m experiments.ufrin.train `
    --epochs 1 `
    --limit-train 4 `
    --batch-size 2 `
    --skip-target-eval `
    --device cpu `
    --out-dir results\ufrin\smoke
```

The full model is intended for the Aire GPU partition. A CPU run of the full
network over many epochs is not practical on this laptop.

## Aire runbook

Aire's own documentation covers account access, Miniforge, and the Slurm GPU
partition: <https://arcdocs.leeds.ac.uk/aire/welcome.html>. Miniforge is the
supported Conda installer on Aire; do not use Anaconda.

### 1. Put the code on Aire

Either push `feature/ufrin` and clone it on Aire, or copy the repository
without `data/` and `results/` using your usual file-transfer tool (WinSCP,
MobaXterm, `scp`, OnDemand, ...). The final training job must run from the
repository root so `python -m experiments.ufrin.train` can import the modules.

### 2. Put the data on scratch

The training and evaluation need:

- `data/afm_height.npz` and `data/afm_height_manifest.json`;
- `data/topography.npz` and `data/topography_manifest.json`;
- the external prepared pool
  `data/Waals epitaxy of 2D materials&afmlevel dataset/` (its `manifest.json`
  and `npz/` directory are used; the TIFF copies are not needed).

Create the scratch directories and copy the files. From a machine that can
reach Aire:

```powershell
scp data/afm_height.npz data/afm_height_manifest.json data/topography.npz data/topography_manifest.json <aire-user>@<aire-login>:/mnt/scratch/users/<aire-user>/trustfill/data/
scp -r "data/Waals epitaxy of 2D materials&afmlevel dataset" <aire-user>@<aire-login>:/mnt/scratch/users/<aire-user>/trustfill/data/
```

On Aire, create the log directory before submitting:

```bash
mkdir -p /mnt/scratch/users/$USER/trustfill/ufrin/logs
```

Off-campus access requires the University SSH gateway or VPN. Follow the
logging-on instructions on the Aire documentation site.

### 3. Create the environment

On an Aire login node, from the repository root:

```bash
module load miniforge
conda env create -f environment-aire.yaml
conda activate trustfill-ufrin
pip install -e ".[ml]"
```

Conda environments must stay in your home directory; training outputs must go
to `/mnt/scratch/users/<user>`. The Slurm job prints the selected torch,
CUDA, and GPU details. Login nodes do not have to show a visible GPU; the
check that matters is the one inside the GPU job.

### 4. Submit training

```bash
cd ~/trust-the-fill       # or wherever you uploaded the code
sbatch experiments/ufrin/run_train_ufrin_aire.sh
```

The job defaults to 120 epochs, batch size 8, one GPU, four CPU cores, and
32 GB of RAM. Default paths are:

- data: `/mnt/scratch/users/$USER/trustfill/data`
- external pool: that data directory plus
  `Waals epitaxy of 2D materials&afmlevel dataset`
- output: `/mnt/scratch/users/$USER/trustfill/ufrin/seed0`
- logs: `/mnt/scratch/users/$USER/trustfill/ufrin/logs`

Useful overrides:

```bash
UFRIN_RUN_NAME=seed1 SEED=1 sbatch experiments/ufrin/run_train_ufrin_aire.sh
TRUSTFILL_DATA_DIR=/mnt/scratch/users/$USER/trustfill/data sbatch experiments/ufrin/run_train_ufrin_aire.sh
UFRIN_EPOCHS=60 sbatch experiments/ufrin/run_train_ufrin_aire.sh
```

The default `UFRIN_RUN_NAME` is `seed${SEED:-0}`. Check progress with:

```bash
squeue -u $USER
tail -f /mnt/scratch/users/$USER/trustfill/ufrin/logs/ufrin_<job-id>.out
```

### 5. Download the weights and results

The run writes `best.pt`, `last.pt`, `run_config.json`, `split.json`,
`history.csv`, `summary.json`, `external_metrics.csv`, `target_metrics.csv`,
and `target_calibration.json` into the run directory. Download the whole run,
for example:

```powershell
scp -r <aire-user>@<aire-login>:/mnt/scratch/users/<aire-user>/trustfill/ufrin/seed0 results\ufrin\
```

Weights and results stay outside Git. Keep `run_config.json` with `best.pt`:
the predictor uses the model configuration to rebuild the network.

### 6. Use the checkpoint locally

```python
from experiments.ufrin.predict import load_predictor

predictor = load_predictor("results/ufrin/seed0", device="auto")
prediction = predictor(masked_image, mask, info=info)
```

To apply the fitted target-domain std scales:

```python
import json

calibration = json.loads(
    open("results/ufrin/seed0/target_calibration.json", encoding="utf-8").read()
)["scale_per_kind"]
predictor = load_predictor(
    "results/ufrin/seed0", device="auto", calibration=calibration
)
```

`target_metrics.csv` reports both raw and two-fold calibrated target
self-supervised scores. `target_calibration.json` contains scales fitted on all
available target samples for deployment; the two-fold CSV shows how the
uncertainty calibration behaves when fitted and scored on separate image
halves.

## Using U-FRIN as an ML method

U-FRIN is registered as the ML method `ufrin` in `trustfill.ML_METHODS`. In
`notebooks/01_dev_pipeline.ipynb`, set `SELECTED_ML_METHODS = ["ufrin"]`. The
wrapper uses `results/ufrin/cpu_seed0` by default (set `UFRIN_RUN_DIR` to use
another run) and applies the saved per-mask-kind `target_calibration.json`.
The notebook's team calibration is skipped for ML methods.

## Data grouping

The external pool includes augmentations and adjacent movie frames. The split
is made on parent acquisition groups, never on files, and near-identical groups
are merged. All augmentations inherit their parent's group. The validation
groups are the merged Rajan `Fig1 1c`/`Fig2 2a` panels and the afMLevel
1042-1048 run; the split is written to `split.json`. Validation uses only base
maps. The full split and calibration protocol are in the design document and
the unit tests.

## U-FRIN Hard-mask FT

The hard-mask fine-tune starts from the external-only best checkpoint and
changes only the training mask distribution, the learning rate, and the
checkpoint-selection criterion. It writes to a new directory and never
overwrites the original run.

```powershell
$py = "$env:USERPROFILE\AppData\Local\anaconda3\envs\trust_the_fill\python.exe"
& $py -m experiments.ufrin.finetune `
    --base-run "results\ufrin\cpu_seed0" `
    --out-dir "results\ufrin\hardmask_ft_seed0" `
    --epochs 20 `
    --eval-every 2 `
    --device cpu
```

The real target cutoff masks all miss exactly the bottom 77 rows. The
experiment therefore uses the `actual` cutoff distribution (60 % exactly 77
rows, 20 % 65-76, 20 % 78-96) rather than the original 16-96 exploratory plan.
Lakes are stratified so about half contain an interior point more than 16
pixels from the nearest known pixel. Kind sampling is 35 % cutoff, 30 % lakes,
12 % scan_lines, 9 % blobs, 7 % random_lines and 7 % dropped_pixels.

Candidate checkpoints are evaluated every two epochs on the fixed external
validation masks. Selection uses
`0.5 * cutoff_NRMSE + 0.5 * lakes_NRMSE`; overall NRMSE, CRPS and coverage are
also recorded. The original epoch-50 checkpoint is evaluated as epoch 0 and
remains untouched. After selection, target self-supervised metrics and fresh
per-kind calibration scales are written to the fine-tune directory. The
target official test is not used to choose a checkpoint.

The fine-tune was rejected: no candidate beat the original checkpoint. The
record is in `notes/2026-12-16-ufrin-hardmask-ft-negative.md`.

## Directional cutoff benchmark

This is an analysis-only benchmark on the 17 complete external validation
images. It compares the current normalized-convolution base, boundary-row
continuation, per-column robust trends, a robust 2-D plane, and U-FRIN at
cutoff depths 16, 32, 64 and 96. It also computes visible-region directional
PSD diagnostics and autocorrelation lengths.

```powershell
$py = "$env:USERPROFILE\AppData\Local\anaconda3\envs\trust_the_fill\python.exe"
& $py -m experiments.ufrin.directional_benchmark `
    --out-dir "results\ufrin\directional_benchmark"
```

Results, plots and the conclusion are in
`results/ufrin/directional_benchmark/experiment_report.md`. No training and no
official hidden test are used.

## Reliability and predictor-complementarity analysis

This analysis compares the existing U-FRIN checkpoint with normalized
convolution, boundary-row continuation, and harmonic fill. It also computes
fixed-weight U-FRIN+B0 fusion, disagreement-risk correlations, risk-coverage
curves, distance-conditioned calibration, error-ranking metrics, and the
shallow-cutoff B1 hybrid. It uses the 17 complete external validation images
and the local target self-supervised samples.

```powershell
$py = "$env:USERPROFILE\AppData\Local\anaconda3\envs\trust_the_fill\python.exe"
& $py -m experiments.ufrin.reliability_analysis `
    --out-dir "results\ufrin\reliability"
& $py -m experiments.ufrin.cutoff_harmonic_supplement
& $py -m experiments.ufrin.fusion_group_cv
```

Results and plots are in `results/ufrin/reliability/`; the report is
`results/ufrin/reliability/experiment_report.md`. No model is trained and no
official hidden test is used.
