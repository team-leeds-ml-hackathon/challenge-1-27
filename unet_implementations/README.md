# UNet implementations

Uncertainty-aware inpainting of the AFM topography images with a UNet that
corrects a classical fill (residual), or predicts the image directly (direct,
for comparison: `compare_unets.ipynb`).

## The idea

A residual-learning approach: the network learns a correction to an image
that has already been filled by a classical method. The Gaussian process
gives better results than the biharmonic fill, but it is slow (about 10 s
per image), and making training samples with it for hundreds of frames would
take far too long in the time given. So every training image is randomly
masked, pre-filled with the biharmonic fill, and paired with its unmasked
original. This gives two benefits:

- the UNet starts from the biharmonic fill (mean = fill + correction), so it
  only has to learn to improve on it, not to beat it from nothing;
- the network specialises in correction rather than image generation.

The UNet also gives a std for every pixel, the uncertainty of its fill.

The hackathon's AFM images are part of the training set: their own gaps are
left untouched, and new masks are added on top, so the network learns the
surfaces of the test set. Only the newly hidden pixels are scored. Because
the network has seen those images, validation is done on real AFM scans that
are held out of training instead.

The hackathon scores with nrmse, nmae, psnr, ssim, pearson, crps,
calib_error, coverage_90 and unc_err_corr. The UNet is trained and validated
on CRPS (divided by the data range), and checkpoints are saved every 5
epochs, so it can be re-validated on all 9 metrics without retraining.

## The pipeline (what was done)

1. **Real scans**: AFM height scans from 7 public datasets (table below) are
   read from their raw files (`build_real_dataset.py`) and tilt-corrected by
   a plane fit (`data.py`). The hackathon images are never levelled.
2. **Split** by whole sample group, never by pixel (`split.py`): 83 real
   scans for training, 24 for validation. All 51 hackathon images are
   training only. The test set is the hackathon's own scoring server.
3. **Flips**: every training image is used 4 ways (original, mirrored
   left-right, mirrored top-bottom, rotated 180°), keeping the scan rows
   horizontal: 536 frames (`training_samples.py`).
4. **Every epoch, every frame becomes a new sample**: a random 256 × 256
   crop (large scans give a different area each time), scaled to 0-1, a
   random mask of one of the 6 challenge mask types (`masks.py`), then the
   biharmonic pre-fill.
5. **The UNet** (`unet_model.py`, adapted from my dissertation,
   [LAFM-UNet](https://github.com/Luke-R-Thomas/LAFM-UNet)): pre-fill +
   mask in, mean + std out. Trained for 75 epochs with the CRPS loss
   (`run_unet_training.py`).
6. **Validation**: the 24 validation scans × 6 mask types (144 fixed
   samples) every epoch. The best epoch is kept, then one factor k scales
   the std to the lowest validation CRPS.
7. **Re-validation** on the equally weighted average of all 9 metrics, each
   compared with biharmonic + constant std (`revalidate_unet_avg.py`,
   `metrics.py`), without retraining.
8. **Testing**: the scoring server, through the team notebook.

`pipeline.ipynb` shows every step with plots: the data, the masks, the
training samples, training per epoch, the two residual models and an example of each
on the hackathon images.

## The models

Two training runs with the same data and seed: residual (`results/unet_main/`)
and direct (`results/unet_direct/`). Each was chosen two ways; every choice
picked epoch 75, so the two models of a run differ only in the std scale k.
Scores on the 144 validation samples (`compare_unets.ipynb`); the average
score is relative to biharmonic + constant std (1.0 = as good, lower is better):

| Model | Type | Chosen on | k | Validation CRPS | Coverage at 90% | Average score |
|---|---|---|---|---|---|---|
| `residual_learning_unet_crps` | residual | CRPS | 1.06 | 0.0240 | 0.85 | 0.914 |
| `residual_learning_unet_avg` | residual | average of the 9 metrics | 1.26 | 0.0242 | 0.89 | **0.751** |
| `direct_unet_crps` | direct | CRPS | 1.00 | 0.0247 | 0.88 | 0.790 |
| `direct_unet_avg` | direct | average of the 9 metrics | 1.06 | 0.0248 | 0.90 | 0.767 |

The residual UNet fills more accurately (nRMSE 0.0449 vs 0.0461, PSNR
31.6 vs 30.6 dB); the direct UNet's std follows its error slightly better.

Each one is in `models/<name>/`: `model.pt` (the weights, about 30 MB, not
in git) and `calibration.json` (k and how it was chosen).

## Two retrained variants (Daniel)

Luke's recipe (residual, chosen on CRPS), changed in one thing each, trained on
a laptop GPU with `experiments/daniel/train_queue.py`. Validation is the same 23
real scans × 6 mask types:

| Model | Change | k | Validation CRPS | Coverage at 90% |
|---|---|---|---|---|
| `residual_learning_unet_150ep` | 150 epochs instead of 75 | 1.06 | 0.0237 | 0.84 |
| `residual_learning_unet_extra_data` | 71 extra thin-film AFM scans (training only) | 1.06 | 0.0239 | 0.85 |
| `residual_learning_unet_150ep_avg` | as `_150ep`, k chosen on the 9-metric average | 1.33 | 0.0239 | 0.89 |
| `residual_learning_unet_extra_data_avg` | as `_extra_data`, k chosen on the 9-metric average | 1.33 | 0.0242 | 0.90 |
| `residual_learning_unet_synthetic_data` | 74 synthetic AFM images by Priyanga Gnanasekar (training only) | 1.06 | 0.0239 | 0.87 |
| `residual_learning_unet_synthetic_data_avg` | as `_synthetic_data`, k chosen on the 9-metric average | 1.19 | 0.0240 | 0.90 |

The extra scans are openly licensed (sources in
`residual_learning_unet_extra_data.py`) and are downloaded by
`experiments/daniel/add_extra_scans.py`; they are not in git. A re-run of
Luke's recipe on the same machine gave 0.0241, so these gains are small.

The synthetic images (added by `experiments/daniel/add_fake_scans.py`, not in git) imitate
the Cardiff diamond scans; 26 of the 100 were left out because they carry validation-scan names.

The `_avg` versions were made like Luke's `residual_learning_unet_avg`, with
`revalidate_unet_avg.py` (no retraining). The re-validation picked the same epoch
as the CRPS choice (150 and 75), so they differ only in the std scale k.

## Options in `run_unet_training.py`

| CONFIG | Choices |
|---|---|
| `residual` | `True`: mean = pre-fill + correction; `False`: the mean is predicted directly (same input and data) |
| `select_on` | `"crps"`, or `"avg"` to also re-validate on the 9 metrics after training (`results/<run>_avg/`) |
| `save_to_models` | `True`: copy the chosen model(s) to `models/<name>/` (never overwrites) |

Model names: `residual_learning_unet_crps` / `_avg` and `direct_unet_crps` / `_avg`.

## Where they are called

- **This folder**: one file per model name (e.g.
  `residual_learning_unet_crps.py`), sharing `unet_runner.py`. Each has
  `predict(masked_image, mask, info=...)`, which returns one mean array and
  one std array for one image, like the Gaussian process.
- **The team pipeline**: `src/trustfill/ml/` links to them, and they are
  registered in `trustfill.ML_METHODS` under the same names (a model without
  `models/<name>/model.pt` is skipped).
- **The team notebook** (`notebooks/01_dev_pipeline.ipynb`): put the names in
  `SELECTED_ML_METHODS`, and in `SUBMIT_METHODS` to score them. They already
  scale their own std, so the team calibration leaves them alone.

## Files

| File | What it does |
|---|---|
| `build_real_dataset.py`, `spm_loader.py` | read the raw scans into `data/training_data/real_scans.npz` |
| `split.py` | train / validation split |
| `data.py`, `utils.py` | load and level the scans; biharmonic fill, plotting helpers |
| `masks.py` | random masks of the 6 challenge types |
| `training_samples.py` | flips, crop, 0-1 scaling, mask and pre-fill |
| `unet_model.py` | the UNet (residual or direct), the CRPS loss and `load_unet` |
| `run_unet_training.py` | training (writes `results/<run>/`, not in git) |
| `metrics.py`, `revalidate_unet_avg.py` | the 9 metrics and the re-validation |
| `unet_runner.py`, `residual_learning_unet_*.py`, `direct_unet_*.py` | prediction for the pipeline |
| `pipeline.ipynb` | the whole pipeline, step by step |
| `compare_unets.ipynb` | residual vs direct on the validation scans |

## Datasets used

| Folder in `data/raw_scans/` | Material | Source |
|---|---|---|
| `cardiff_diamond_ncd` | boron-doped nanocrystalline diamond | [figshare 27277563](https://research-data.cardiff.ac.uk/articles/dataset/Data_for_Inhomogeneities_across_boron-doped_nanocrystalline_diamond_films_/27277563) |
| `cardiff_diamond_aln` | diamond seeding / early growth on AlN | [figshare 27052675](https://research-data.cardiff.ac.uk/articles/dataset/Thick_adherent_diamond_films_on_AlN_with_low_thermal_barrier_resistance_-_data/27052675) |
| `dtu_oxide_films` | TiO2 and ZnO thin films | [figshare 24573367](https://data.dtu.dk/articles/dataset/Understanding_the_light_induced_hydrophilicity_of_metal-oxide_thin_films_Data/24573367) |
| `sheffield_mapbi3` | MAPbI3 perovskite films | [figshare 31890619](https://orda.shef.ac.uk/articles/dataset/Ammonium_thiocyanate_enables_i_in-situ_i_structural_templating_of_MAPbI_sub_3_sub_i_via_i_quasi-2D_perovskite_scaffold/31890619) |
| `sheffield_perovskite_led` | BABr / CsPbBr3 perovskite films | [figshare 23946990](https://orda.shef.ac.uk/articles/dataset/The_role_of_the_organic_cation_in_developing_efficient_green_perovskite_LEDs_based_on_2D_3D_perovskite_heterostructures/23946990) |
| `sheffield_ba2mapb2i7` | BA2MAPb2I7 perovskite films | [figshare 32923832](https://orda.shef.ac.uk/articles/dataset/Crystal-Growth-Controlled_Exciton_Funneling_in_BA_sub_2_sub_MAPb_sub_2_sub_I_sub_7_sub_Ruddlesden_Popper_Perovskite_Thin_Films/32923832) |
| `bcp_pe_b_peo` | PE-b-PEO block copolymer films (3 scans kept) | raw data deposit for "A Pathway Toward Sub-10 nm Surface Nanostructures Utilizing Block Copolymer Crystallization Control" |

## Excluded data

Scans left out by hand (incomplete scans, and block-copolymer scans that don't
look like the challenge surfaces) are listed, with the reason, in
`CONFIG["removed"]` in `build_real_dataset.py` (`removed_table()` in
`pipeline.ipynb` shows them). Their raw files are kept in
`data/raw_scans/<source>/`; the loaders (`load_real_dataset`, `load_split`,
`data.load_data`) always leave them out.

## Rebuilding the data

The data folders are not in git (see `.gitignore`). To rebuild them, download
the datasets above into `data/raw_scans/<folder>/`, then run:

    python build_real_dataset.py    # -> data/training_data/real_scans.npz
    python split.py                 # -> data/training_data/split.json
