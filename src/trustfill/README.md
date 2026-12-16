# The `trustfill` package

This is the one place where the method interface is described. The templates
repeat the same rules as comments, so you can work from the file you copied.

## Layout

```text
src/trustfill/
├── __init__.py          registries: RECONSTRUCTORS and METHODS (UQ)
├── data.py              load and check the masked datasets in data/
├── scoring.py           download data, official scoring, saving results
├── reconstruct/         reconstruction (inpainting) methods
│   ├── biharmonic.py
│   └── template_reconstruct.py
├── uq/                  uncertainty (UQ) methods
│   ├── baseline.py      calibrated global baseline
│   ├── distance.py
│   ├── roughness.py
│   ├── disagreement.py
│   ├── _common.py       shared input/output checks (not a method)
│   └── template_uq.py
├── calibration/         offline baseline calibration
│   ├── calibrate_baseline.py
│   └── calibration_params.json
└── _vendor/
    └── scoring_client.py   exact copy of the organisers' client; don't edit
```

## Method interface

Every method is a plain function in its own file.

```python
# reconstruct/<method_id>.py
def reconstruct(masked_image, mask) -> mean: ...

# uq/<method_id>.py
def estimate_std(masked_image, mask, mean, *, mask_kind) -> std: ...
```

- `masked_image`: 2-D array in the original units (e.g. nm). Observed pixels
  are finite; missing pixels are NaN.
- `mask`: 2-D boolean array. `True` = missing, `False` = observed.
- `mean`: the full image returned by `reconstruct`. Missing pixels filled,
  observed pixels unchanged, finite everywhere.
- `mask_kind`: one of `scan_lines`, `random_lines`, `lakes`, `blobs`,
  `dropped_pixels`, `cutoff`.
- `std`: 2-D standard deviation map (not variance) in the same units. Finite,
  greater than 0 at missing pixels and exactly 0 at observed pixels.

Rules for all methods:

- Don't modify the inputs in place.
- Keep the shape and units. If your method normalises the image, undo it
  before returning.
- Return a NumPy array, not a dictionary or wrapper object.

`tests/test_methods.py` runs every registered method on small synthetic images
and checks these rules. Run it with `pytest`.

## Adding a method

1. Copy `reconstruct/template_reconstruct.py` or `uq/template_uq.py` to a new
   file in the same folder, named after your method (e.g. `uq/my_method.py`).
2. Fill in the function body.
3. Register it in `__init__.py` with one import and one dictionary entry:

   ```python
   from .uq.my_method import estimate_std as my_method_std
   METHODS["my_method"] = my_method_std
   ```

4. Run `pytest`, then select the method ID in the notebook
   (`RECONSTRUCTION_METHOD`, or `SELECTED_UQ_METHODS` / `SUBMIT_UQ_METHODS`).

Don't register the template files themselves. UQ methods must currently be
independent of the baseline: don't import `uq/baseline.py` or its calibration.

## Calibrated baseline

The `baseline` UQ method predicts one value per image:

```text
std = alpha * std(observed pixels)
```

`alpha` is a single number fitted by Gaussian maximum likelihood, one per
reconstruction method, and stored in `calibration/calibration_params.json`.
The notebook loads the alpha for the selected reconstructor.

The calibration is self-supervised; hidden ground truth is never used:

1. Take official masks from the same dataset as shape templates, grouped by
   mask kind.
2. For each image and each mask kind, pick one template and the best of four
   horizontal/vertical flips, and keep only the pixels that are visible in
   that image.
3. Reconstruct with the original mask plus this artificial mask.
4. Compare the reconstruction with the true values at the artificial pixels,
   which were visible all along.

The datasets used, seed, thresholds and counts are recorded in the JSON. The
images are the challenge inputs themselves, so this is transductive: state it
as an assumption, not as an independent validation. So far only `topography`
and `afm_height` were used.

Recalibrate after changing a reconstruction method or the data:

```text
python -m trustfill.calibration.calibrate_baseline
```

The notebook never runs the calibration; it only reads the JSON.
