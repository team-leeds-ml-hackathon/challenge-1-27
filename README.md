# Challenge 1.27 — Trust the Fill

Team Leeds' code for Challenge 1.27: fill in the missing parts of AFM, PFM,
KPFM and STEM images and give a per-pixel uncertainty. The challenge is
described in [`supplied_materials/Introduction.md`](supplied_materials/Introduction.md).

## Setup

One time, from the repository root:

```text
conda create -n hackathon-env -c conda-forge python=3.13
conda activate hackathon-env
pip install -r requirements.txt       # installs the trustfill package and dev tools
git config --unset core.hooksPath     # only if set earlier
pre-commit install
```

`requirements.txt` installs our code as the `trustfill` package in editable
mode (`pip install -e ".[dev]"`), so your edits take effect without
reinstalling. ML methods also need `pip install -r requirements-ml.txt`.
All dependency versions are listed in [`pyproject.toml`](pyproject.toml).

After `pre-commit install`, a few quick checks run every time you commit. If a
check changes a file (for example, it clears notebook outputs), the commit
stops: run `git add` and commit again. That's normal, not an error.

Check everything works with `pytest`.

## Current methods

- Reconstruction: `biharmonic`.
- Uncertainty (UQ): `baseline`, `distance`, `roughness`, `disagreement`.
- Joint (mean and std from one model): `gp`, a Gaussian process. It is slow
  (about 10 s per image). Select it in the main notebook, or explore it in
  [`notebooks/02_gp_analysis.ipynb`](notebooks/02_gp_analysis.ipynb).
- ML (pre-trained, weights not in Git): `ufrin`, when its run directory
  (`results/ufrin/cpu_seed0`, including weights and calibration) is present.
  Select it in the main notebook with `SELECTED_ML_METHODS = ["ufrin"]`.

Every UQ and joint method's std is calibrated: multiplied by one fitted scale
per mask kind. `baseline` (std of the observed pixels, calibrated) is the reference
to beat. ML methods apply their own std scaling. Each contributor may add one
reconstruction and one UQ method; duplicates will be merged later.

How methods work, how to add one, and how calibration works:
[`src/trustfill/README.md`](src/trustfill/README.md).

## Notebook and data

- To see how every method compares (accuracy, uncertainty and time, on
  topography), open [`notebooks/04_method_comparison.ipynb`](notebooks/04_method_comparison.ipynb).
  It loads our saved scores, so it runs without the server; to rerun everything:
  `python -m trustfill.analysis.runner --all --maps 1 --local-check`.
- To compare finished models on all 9 server metrics (overall, per mask kind and
  as one score), open [`notebooks/03_model_analysis.ipynb`](notebooks/03_model_analysis.ipynb)
  and list them in `MODELS`. For slow models run the same loop as a script:
  `python -m trustfill.analysis.runner --models biharmonic+baseline --all-ml`.
- Open [`notebooks/01_dev_pipeline.ipynb`](notebooks/01_dev_pipeline.ipynb).
- Choose methods in Section 01: `SELECTED_UQ_METHODS` (each paired with
  `RECONSTRUCTION_METHOD`), `SELECTED_JOINT_METHODS` (e.g. `["gp"]`), and
  `SELECTED_ML_METHODS` (e.g. `["ufrin"]`). With the slow `gp`, set
  `LOCAL_SAMPLES_PER_KIND = 8` to keep the local check to a few minutes.
- The selected dataset is downloaded into `data/` the first time.
- Calibration is on by default (`USE_CALIBRATION = True`). Section 05 scores
  the methods locally on self-supervised samples, without the server.
- After editing code in `src/trustfill/`, restart the kernel and run all cells.
- Official scoring is off by default (`SUBMIT = False`); with it on, the
  methods in `SUBMIT_METHODS` are sent. Results go to `results/<timestamp>/`.
- `data/` and `results/` stay on your computer: they are ignored by Git.

## Repository layout

```text
src/trustfill/       shared code (reviewed via PR)
notebooks/           shared notebooks
experiments/<name>/  your own experiments
tests/               run with pytest
supplied_materials/  organisers' files: don't edit
```

## How we work

- Work on a branch, open a PR into main.
- Your own experiments go in your folder; shared code changes get a quick review.
- Don't commit data, results or keys.
- New methods: copy a template.
