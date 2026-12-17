# The `trustfill` package

This is the one place where the method interface is described. The templates
repeat the same rules as comments, so you can work from the file you copied.

## Layout

```text
src/trustfill/
├── __init__.py          registries: RECONSTRUCTORS, UQ_METHODS, JOINT_METHODS, TRAINED_METHODS, ML_METHODS
├── interface.py         ImageInfo, Prediction, Sample: the types every method uses
├── pipeline.py          runs a method on a dataset and enforces the output rules
├── local_scoring.py     score a method locally on self-supervised samples (no server)
├── data.py              load and check the masked datasets in data/
├── scoring.py           download data, official scoring, saving results
├── reconstruct/         reconstruction (inpainting) methods
│   ├── biharmonic.py
│   ├── harmonic.py      Laplace fill (Mounika)
│   ├── kriging.py       local Gaussian-process fill (Mounika)
│   ├── telea.py         OpenCV Telea and Navier-Stokes inpainting (Mounika)
│   └── template_reconstruct.py
├── uq/                  uncertainty (UQ) methods
│   ├── baseline.py      global baseline: std of the observed pixels
│   ├── distance.py
│   ├── roughness.py
│   ├── disagreement.py
│   ├── _common.py       shared input/output checks (not a method)
│   └── template_uq.py
├── joint/               methods that return mean and std together
│   ├── gp.py            Gaussian process (slow: about 10 s per image)
│   ├── template_joint.py
│   └── template_trained.py   for methods that learn from data first
├── ml/                  models trained beforehand (weights not in git)
│   ├── residual_learning_unet_crps.py   UNet from unet_implementations/ (chosen on CRPS)
│   ├── residual_learning_unet_avg.py    the same UNet, chosen on the 9-metric average
│   ├── direct_unet_crps.py   the non-residual UNet (mean predicted directly), chosen on CRPS
│   ├── direct_unet_avg.py    the same direct UNet, chosen on the 9-metric average
│   ├── residual_learning_unet_150ep.py       the residual UNet trained for 150 epochs
│   ├── residual_learning_unet_extra_data.py  the residual UNet with extra thin-film scans
│   ├── residual_learning_unet_150ep_avg.py       the 150-epoch UNet, chosen on the 9-metric average
│   ├── residual_learning_unet_extra_data_avg.py  the extra-data UNet, chosen on the 9-metric average
│   ├── residual_learning_unet_synthetic_data.py      the residual UNet with Priyanga's synthetic images
│   ├── residual_learning_unet_synthetic_data_avg.py  the same, chosen on the 9-metric average
│   ├── mask_specific.py the best model for each mask kind (gp or a U-Net), as one method
│   ├── download.py      fetches the weights from Hugging Face (team-leeds-ml-hackathon/trustfill-unets)
│   └── template_ml.py
├── analysis/            compare finished models on the official server
│   ├── runner.py        run, time and score a list of models (error maps optional, resumable); also a script
│   ├── local_check.py   local self-supervised check of the non-ML models; also a script
│   ├── tables.py        metrics as errors, ratios to a reference, one score; time, best per mask kind
│   └── plots.py         the plots of notebooks 03 and 04
├── calibration/         offline calibration: one std scale per mask kind
│   ├── samples.py       self-supervised samples (extra hidden pixels)
│   ├── calibrate.py     fits the scales; run as a script
│   └── calibration_params.json
└── _vendor/
    └── scoring_client.py   exact copy of the organisers' client; don't edit
```

## Method interface

There are five kinds of method. Pick the one that fits and copy its template.

```python
# reconstruct/<method_id>.py: fill the gaps
def reconstruct(masked_image, mask, *, info) -> mean

# uq/<method_id>.py: say how uncertain a fill is
def estimate_std(masked_image, mask, mean, *, info) -> std

# joint/<method_id>.py: both at once (ensembles, Gaussian processes, ...)
def predict(masked_image, mask, *, info) -> Prediction(mean, std)

# joint/<method_id>.py: methods that learn from data (trained networks, ...)
class MyMethod:
    def fit(self, samples): ...                              # called once
    def predict(self, masked_image, mask, *, info) -> Prediction(mean, std)

# ml/<method_id>.py: a model trained beforehand, outside the pipeline
def is_available() -> bool                                   # are its weights on this machine?
def predict(masked_image, mask, *, info) -> Prediction(mean, std)
```

ML methods work like joint methods, with three differences: their weights
are never committed, so `is_available()` says whether they are on this
machine (the tests skip the method when they aren't); they apply their own
std scaling, so the team calibration leaves them alone; and their training
lives in the owner's own folder (e.g. `unet_implementations/`).

To get the team's trained weights, run `python -m trustfill.ml.download` from the
repository root (the notebook does this for you when ML methods are selected). It
copies any missing files from the public Hugging Face repository
`team-leeds-ml-hackathon/trustfill-unets`.

Inputs:

- `masked_image`: 2-D array in the original units (e.g. nm). Observed pixels
  are finite; missing pixels are NaN.
- `mask`: 2-D boolean array. `True` = missing, `False` = observed.
- `mean` (UQ methods only): the full image returned by a reconstruction method.
- `info`: an `ImageInfo` with `dataset`, `image_id`, `mask_kind` (one of
  `scan_lines`, `random_lines`, `lakes`, `blobs`, `dropped_pixels`,
  `cutoff`), `missing_fraction` and `seed`. Use `info.seed` for any
  randomness (`np.random.default_rng(info.seed)`); it's fixed per image, so
  results don't depend on the order images are processed in. Ignore `info` if
  you don't need it.
- `samples` (trained methods only): a list of `Sample`s, each with
  `masked_image`, `mask`, `info` and usually `truth` and `eval_mask` (the true
  values and where they can be compared). They can come from the challenge
  images with extra pixels hidden on purpose, or from external images with
  added masks. Never train on anything returned by the scoring server.

Outputs:

- `mean`: 2-D array, same shape and units, finite at every missing pixel.
- `std`: 2-D standard deviation (not variance), same shape and units, finite
  and greater than 0 at every missing pixel.
- `Prediction(mean, std)`: a named pair; `mean, std = predict(...)` works.

The pipeline puts the observed pixels back into `mean` and sets `std` to 0 at
observed pixels, so you don't need to.

Rules for all methods:

- Don't modify the inputs in place.
- Keep the shape and units. If your method normalises the image, undo it
  before returning.
- Heavy libraries (torch etc.) are imported inside the method, not at the top
  of the file, and must still run on a CPU.

`tests/test_methods.py` runs every registered method on small synthetic images
and checks these rules. Run it with `pytest`.

## Running a method on a dataset

`pipeline.py` turns any method into a *predictor*,
`predictor(masked_image, mask, *, info) -> Prediction`, and runs it on every
image:

```python
from trustfill import RECONSTRUCTORS, UQ_METHODS
from trustfill.data import load_dataset
from trustfill.interface import make_infos
from trustfill.pipeline import pair, run_method

data, manifest = load_dataset("topography")
infos = make_infos("topography", manifest)

predictor = pair(RECONSTRUCTORS["biharmonic"], UQ_METHODS["distance"])
predictions = run_method(predictor, data, infos, method_name="biharmonic+distance")
# predictions = {image_id: {"mean": ..., "std": ...}}, ready for scoring
```

A joint or ML method is already a predictor. For a trained method:
`model = MyMethod(); model.fit(samples); predictor = model.predict`.

`run_method` puts the observed pixels back into `mean` and sets `std` to 0 at
observed pixels. It stops with an error naming the method and image if a
result has the wrong shape, is NaN or infinite at a missing pixel, or has a
std that isn't greater than 0 at a missing pixel (checked as float32, the way
the scoring client sends it).

### Building methods out of other methods

```python
from trustfill.pipeline import by_mask_kind, calibrated

# A different reconstruction for cutoff images, biharmonic for the rest.
# Works the same way for UQ methods and predictors.
reconstruct = by_mask_kind({"cutoff": my_cutoff_reconstruct}, default=RECONSTRUCTORS["biharmonic"])

# Multiply a predictor's std by one scale per mask kind. All six kinds need a
# scale; a missing one is an error, never a silent 1.
predictor = calibrated(pair(reconstruct, UQ_METHODS["distance"]), scale_per_kind)
```

## Adding a method

1. Copy the template for your kind of method to a new file in the same folder,
   named after your method (e.g. `uq/my_method.py`).
2. Fill in the function body.
3. Register it in `__init__.py` with one import and one dictionary entry:

   ```python
   from .uq.my_method import estimate_std as my_method_std
   UQ_METHODS["my_method"] = my_method_std
   ```

   Use `RECONSTRUCTORS`, `UQ_METHODS`, `JOINT_METHODS`, `TRAINED_METHODS` or `ML_METHODS`
   (register the class itself for trained methods).

4. Run `pytest`, then select the method ID in the notebook
   (`RECONSTRUCTION_METHOD`, `SELECTED_UQ_METHODS`, `SELECTED_JOINT_METHODS` or
   `SELECTED_ML_METHODS`,
   and `SUBMIT_METHODS` to send it for scoring). Trained methods can't be
   selected in the notebook yet.

Don't register the template files themselves. After adding a UQ or joint
method, calibrate it (see below).

## Calibration

Most UQ methods get the *shape* of the uncertainty roughly right (bigger far
from data, bigger on rough ground) but not its *size*. Calibration multiplies
a method's std by one number per mask kind, chosen so the std matches the
errors the method really makes. Every UQ and joint method is calibrated this
way, including the `baseline` (std of the observed pixels), which makes it
the calibrated reference the other methods must beat.

The true values inside the challenge's holes are only on the scoring server,
so calibration uses self-supervised samples (`calibration/samples.py`):

1. For each image and mask kind, take an official mask of that kind from
   another image of the same dataset and use it to hide extra visible pixels.
   Try a few flips and keep the one that hides the most. Cutoff holes stay at
   the bottom (where the scan ends), and cutoff images get no artificial
   cutoff hole.
2. Run the method on the image with its own and the extra holes. The masked
   image is NaN on all of them, so the method can't see the answer.
3. Compare the fill with the true values at the extra pixels only.
4. For each mask kind, the scale is the Gaussian maximum-likelihood value
   `sqrt(mean(((truth - mean) / std) ** 2))` over all compared pixels.

The scales are stored in `calibration/calibration_params.json`, keyed by
method name (`"biharmonic+distance"` for a pair, the method ID for a joint
method), with the datasets, seed and date used. Apply them with
`calibrated(predictor, load_scale_per_kind(name))`.

Calibration uses the visible pixels of the challenge images themselves
(`afm_height` and `topography` so far), never hidden ground truth. These are
the same images the server scores, so state it as an assumption of the
method, not as an independent test. Scales for other datasets are
extrapolated.

Recalibrate after adding or changing a method, or when data changes (needs
the datasets in `data/`; it stops if one is missing):

```text
python -m trustfill.calibration.calibrate                        # all registered UQ and joint methods
python -m trustfill.calibration.calibrate --uq distance --joint  # just one
python -m trustfill.calibration.calibrate --joint               # all UQ methods, skip the GP
python -m trustfill.calibration.calibrate --uq --joint gp        # just the GP (about 70 minutes)
```

Trained methods aren't calibrated by this script yet, because they need to be
fitted first. ML methods aren't calibrated here at all: they scale their own
std. The notebook never runs the calibration; it only reads the JSON.

## Comparing models on the server

`analysis/` runs any list of models (pairs such as `"biharmonic+distance"`,
joint methods, ML methods) on one or more datasets, times each, scores it on
the official server and saves the results in
`results/model_analysis/<timestamp>/` (`official_scores.csv` has a `seconds`
column). `notebooks/03_method_comparison.ipynb` compares the methods step by step, for
the judges, and by default loads the saved scores in
`notebooks/comparison_results/` (metrics only, no images). For slow models run
the loop as a script and load the run in a notebook:

```text
python -m trustfill.analysis.runner --models biharmonic+baseline gp --all-ml --datasets topography
python -m trustfill.analysis.runner --all --maps 1 --local-check        # every method, error maps, local check
python -m trustfill.analysis.runner --all --resume results/model_analysis/<timestamp>   # carry on after a stop
```

`--all` is every reconstruction + UQ pair (`--all-pairs`), every joint method
(`--all-joint`) and every ML method whose weights are here (`--all-ml`).
`--maps N` asks the server for N error-map rows per mask kind; **error maps
contain ground truth: look only, never train or tune on them, never commit
them.** `--local-check` then runs the local self-supervised check
(`local_check.py`, non-ML models only) into the same folder; `--no-submit`
runs and times the models without the server.

The comparison score turns each of the 9 metrics into an error (0 = perfect),
divides it by a reference model's error on the same dataset and mask kind, and
averages the 9 ratios (1.0 = as good as the reference, lower is better), as
in `unet_implementations/metrics.py`. Use it to compare methods, never to tune them.

## Local self-supervised score

`local_scoring.py` scores a method on the same kind of self-supervised samples,
with the official metrics (`nrmse`, `crps`, `coverage_90`, `calib_error`,
`unc_err_corr`) per mask kind. No server and no hidden ground truth are used,
so it can be run as often as you like.

```python
from trustfill.calibration.calibrate import make_samples, predict_samples
from trustfill.local_scoring import score_rows, summarise, two_fold_calibrated_rows

samples = make_samples(["topography"], seed=0)
predictions = predict_samples(predictor, samples, method_name="biharmonic+distance")
print(summarise(score_rows(samples, predictions)))                 # raw std
print(summarise(two_fold_calibrated_rows(samples, predictions)))   # calibrated std
```

For calibrated scores, the images are split into two halves by ID: the
scales are fitted on one half and the other half is scored, then the halves
swap. Scoring on the images the scales were fitted on would flatter the
method, because the artificial holes largely repeat (there are only a few
official masks per kind, and all cutoff masks are the same).

The local numbers are close to, but not the same as, the server's: the holes
are artificial, the data range comes from visible pixels only, and the images
are the ones calibration used.
