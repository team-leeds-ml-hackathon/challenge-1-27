# Classical methods

This package contains the classical inpainting (reconstruction) and UQ
(uncertainty quantification) methods used by the integration notebook.

## Current state

- Implemented inpainting method: `biharmonic`.
- UQ methods: `baseline`, `distance`, `roughness`, `disagreement`.
- The notebook defaults to all four UQ methods and can select any subset
  independently from the inpainting method. An empty `SELECTED_UQ_METHODS` list
  is also supported and skips UQ and official scoring.

## UQ independence and collaboration

UQ methods are independent of the baseline. A UQ module may use the neutral
input/output helpers in `_uq_common.py`, but it must not import `uq_baseline.py`
or the baseline calibration. The common interface is the only required
integration with the reconstruction.

The three non-baseline reference methods (`distance`, `roughness`, and
`disagreement`) were separated from the baseline's old mask-kind factors and
now use their own analytic shape terms with the observed-image scale. Their
individual calibration coefficients are not fitted by the current baseline
calibration run and can be improved independently.

The current inpainting and UQ selections are independent. A future UQ method
that is mathematically specific to one reconstructor must state that constraint
in its module docstring and in this README.

For collaboration, each contributor may implement one inpainting method and one
UQ method. If multiple contributors supply duplicate UQ implementations, the
integration owner will consolidate them during final integration.

## Calibrated baseline

The `baseline` UQ method is intentionally not a fixed heuristic. It uses:

```text
std = alpha * std(observed pixels)
```

where `alpha` is a single dimensionless parameter fitted by Gaussian maximum
likelihood from reconstruction residuals. The method therefore estimates the
scale of reconstruction error rather than the roughness or mask geometry of the
image. It contains no mask-kind factors and no fixed percentage-of-range floor.

### Calibration data protocol

The challenge provides masked images only. The current calibration therefore
uses a self-supervised protocol:

1. Reuse official masks from the selected datasets as shape templates, grouped
   by official mask kind.
2. For each target image and each artificial mask kind, choose one template and
   the best of four horizontal/vertical flips.
3. Intersect the template with the target image's originally visible pixels.
4. Reconstruct with the union of the original mask and the artificial mask.
5. Evaluate residuals only at the artificial pixels, whose true values are
   already visible in the input. Original missing pixels never provide
   calibration truth.

The current protocol uses both locally available datasets, a fixed seed, all six
mask kinds, and one sample per target image and artificial mask kind. The exact
counts, thresholds, seed, and data are recorded in `calibration_params.json`.
The two datasets overlap the official test inputs, so this calibration is
transductive and is a stated limitation rather than an independent validation.

The calibration is a one-parameter Gaussian MLE, not an ML model. Regenerate it
from the repository root with:

```text
python -m src.classical_methods.calibrate_baseline
```

`calibrate_baseline.py` is an offline tool and is not imported by the runtime
notebook. Runtime code loads only `calibration_params.json` through
`uq_baseline.py`.

The notebook binds the fitted alpha for the currently selected reconstruction
method. If a new reconstruction method has no calibration entry, run the
calibration script with that method and select it again.

## One method, one file, one function

Each method lives in its own Python module and exposes one public standard
function. Method implementations must not be added to `biharmonic.py` or to
`__init__.py`; `__init__.py` only registers imported functions.

The baseline module exposes a factory that returns the standard UQ function
after binding the calibrated alpha. Its registered callable has the same
signature as every other UQ method.

Selectable UQ method modules are named `uq_<method_id>.py`, including
`uq_baseline.py`. The leading underscore in `_uq_common.py` marks it as an
internal contract helper, not a selectable UQ method; it is not imported into
`METHODS`.

### Inpainting / reconstruction method

Required function:

```python
def reconstruct(masked_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ...
```

- Module file name: `<method_id>.py`, for example `my_inpainting.py`.
- Required function name: `reconstruct`.
- Input `masked_image`: two-dimensional array in the original physical units.
  Observed pixels are finite; missing pixels are NaN.
- Input `mask`: two-dimensional boolean array. `True` marks a missing pixel;
  `False` marks an observed pixel.
- Output `mean`: full two-dimensional mean image with the same shape and units
  as `masked_image`. Missing pixels are filled, observed pixels are preserved,
  and every output value is finite.

### UQ method

Required function:

```python
def estimate_std(
    masked_image: np.ndarray,
    mask: np.ndarray,
    mean: np.ndarray,
    *,
    mask_kind: str,
) -> np.ndarray:
    ...
```

- Module file name: `uq_<method_id>.py`, for example `uq_my_method.py`.
  The calibrated baseline is implemented in `uq_baseline.py`; the shared
  contract helpers are in `_uq_common.py`.
- Required function name: `estimate_std`.
- Input `masked_image`: same contract as for inpainting.
- Input `mask`: same contract as for inpainting.
- Input `mean`: the full reconstructed mean image returned by `reconstruct`.
- Input `mask_kind`: official mask-type string. Valid values are
  `scan_lines`, `random_lines`, `lakes`, `blobs`, `dropped_pixels`, and `cutoff`.
- Output `std`: two-dimensional standard deviation map with the same shape and
  units as `masked_image`. It must be finite, positive at missing pixels, and
  zero outside the missing mask. Return standard deviation, not variance.

## Shared method rules

- Do not modify `masked_image`, `mask`, or `mean` in place.
- Do not change the image shape, image ID, dataset name, mask-type name, or
  spatial resolution.
- Keep height values in their input physical units. Any method-specific
  normalization must happen inside the method and must be reversed before the
  result is returned.
- Return a NumPy array, not a dictionary or wrapper object.
- The registry IDs are separate for inpainting and UQ. The same ID may exist in
  both registries because the dictionaries are separate.

## Templates

The templates contain the complete required signature and comments. A teammate
only needs to copy the relevant template and implement the function body.

- `template_inpainting.py` for a new inpainting method.
- `template_uq.py` for a new UQ method.

Do not import or register the template files themselves. UQ templates must stay
independent of the baseline and its calibration.

### Minimal teammate workflow

1. Copy the relevant template to a new file named after the method:
   - inpainting: `<method_id>.py`
   - UQ: `uq_<method_id>.py`
2. Implement the standard function.
3. Keep input/output names and shapes exactly as in the template.
4. Send the completed file to the integration owner, or register it directly
   with the two lines shown below.

The implementation itself does not need to modify the notebook, the registry,
or any other method file.

## Registration

Registration is explicit and central. Add the import and one dictionary entry
to `__init__.py`.

Inpainting method:

```python
from .my_inpainting import reconstruct as my_inpainting_reconstruct

RECONSTRUCTORS["my_inpainting"] = my_inpainting_reconstruct
```

UQ method:

```python
from .uq_my_method import estimate_std as my_method_std

METHODS["my_method"] = my_method_std
```

After registration, select the method ID in the notebook:

- inpainting: `RECONSTRUCTION_METHOD`
- UQ: `SELECTED_UQ_METHODS` and, for submission, `SUBMIT_UQ_METHODS`

The current UQ registry contains the calibrated baseline plus the three
independent reference methods:

```python
METHODS = {
    "baseline": make_calibrated_baseline(alpha_for_selected_reconstructor),
    "distance": distance_std,
    "roughness": roughness_std,
    "disagreement": disagreement_std,
}
```

## File layout

```text
src/classical_methods/
├── README.md
├── __init__.py
├── _uq_common.py
├── biharmonic.py
├── uq_baseline.py
├── uq_disagreement.py
├── uq_distance.py
├── uq_roughness.py
├── calibration_params.json
├── calibrate_baseline.py
├── template_inpainting.py
└── template_uq.py
```
