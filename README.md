# Challenge 1.27 — Trust the Fill

Classical inpainting and uncertainty quantification (UQ) integration for the
Challenge 1.27 masked-image reconstruction task.

## Current methods

- Inpainting baseline: `biharmonic`.
- UQ methods: `baseline`, `distance`, `roughness`, `disagreement`.

The inpainting and UQ methods are selected independently in the notebook.
`baseline` is a residual-calibrated global method whose alpha is fitted for each
reconstruction method; the notebook binds the alpha for the selected
reconstructor. `distance`, `roughness`, and `disagreement` are independent
analytic reference methods and do not import or use the baseline calibration.

For collaboration, each contributor may add one inpainting method and one UQ
method. Duplicated UQ implementations will be consolidated during final
integration. The method registries live in
[`src/classical_methods/__init__.py`](src/classical_methods/__init__.py).

## Method interfaces

Every method is a plain function in its own module. The canonical parameter and
output names are:

```python
# Inpainting: missing pixels are filled; observed pixels are preserved.
def reconstruct(masked_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return mean."""

# UQ: estimate a standard deviation map for the reconstruction.
def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    mask_kind: str,
) -> np.ndarray:
    """Return std."""
```

- `masked_image`: original-height-unit image with NaN at missing pixels.
- `mask`: boolean mask; `True` means missing, `False` means observed.
- `mean`: full reconstructed mean image returned by the inpainting function.
- `mask_kind`: official mask-type string.
- `mean` and `std` are full two-dimensional arrays with the same shape and units
  as the input image.

The complete interface contract, mask convention, naming rules, and registration
steps are in [`src/classical_methods/README.md`](src/classical_methods/README.md).

## Baseline calibration

The baseline uses:

```text
std = alpha * std(observed pixels)
```

The dimensionless `alpha` is a single global maximum-likelihood scale fitted
from reconstruction residuals. It is not a neural network or learned feature
model.

The current calibration is self-supervised: artificial masks are added inside
the originally visible parts of the downloaded challenge images, and residuals
are evaluated only at those newly hidden pixels. Hidden ground truth is never
used. The protocol and fitted alpha are stored in
[`src/classical_methods/calibration_params.json`](src/classical_methods/calibration_params.json).

Regenerate the calibration after a reconstruction or data change:

```text
python -m src.classical_methods.calibrate_baseline
```

This self-supervised protocol is transductive because it uses the visible
pixels of the challenge images. It should be treated as a stated assumption of
the baseline, not as an independent held-out evaluation.

## Adding a method

1. Copy the relevant template:
   - [`template_inpainting.py`](src/classical_methods/template_inpainting.py)
   - [`template_uq.py`](src/classical_methods/template_uq.py)
2. Rename the copy to `<method_id>.py` for inpainting or `uq_<method_id>.py`
   for UQ.
3. Implement the required function.
4. Register it in [`src/classical_methods/__init__.py`](src/classical_methods/__init__.py)
   with two lines: one import and one dictionary entry.

UQ methods must be independent of the baseline: do not import `uq_baseline.py`
or the baseline calibration. Do not put other methods inside `biharmonic.py`,
and do not import or register the template files themselves.

## Notebook and data

- Open [`notebooks/01_classical_pipeline.ipynb`](notebooks/01_classical_pipeline.ipynb).
- The selected dataset is downloaded into `data/` by the official scoring
  client when its NPZ is absent.
- `data/` is local, gitignored, and must never be committed.
- Official scoring results are written to `results/<timestamp>/` and are ignored by Git.
- Official scoring is disabled by default (`SUBMIT = False`).

## How we work

- Work on a branch, open a PR into main.
- Your own experiments go in your folder; shared code changes get a quick review.
- Don't commit data, results or keys.
- New methods: copy a template.

### One-time setup

```text
git config --unset core.hooksPath   # only if set earlier
pip install pre-commit
pre-commit install
```

After that, a few quick checks run every time you commit. If a check changes a
file (for example, it clears notebook outputs), the commit stops: run `git add`
and commit again. That's normal, not an error.
