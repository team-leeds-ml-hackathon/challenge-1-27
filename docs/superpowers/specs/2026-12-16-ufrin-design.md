# U-FRIN: uncertainty-aware Fourier residual inpainting for AFM

**Date:** 2026-12-16
**Status:** approved design
**Owner:** feature/ufrin
**Target challenge data:** `afm_height` and `topography`
**Training hardware:** University of Leeds Aire GPU partition; CPU-only laptop is for
smoke tests, not full training.

## Goal

Train a third inpainting model that is complementary to the Gaussian-process
and residual U-Net models. Its contribution is a global Fourier branch that can
model long-range texture and periodic surface structure, plus an explicit
Gaussian predictive distribution. It is trained from external AFM height maps
and evaluated self-supervised on the official AFM images.

The research hypothesis is narrower than "FFC is better everywhere":

1. An FFC global branch should help most on `lakes` and `cutoff`, where the
   missing region is large or directional and the visible part must supply a
   long-range prior.
2. It may not beat a strong local model on small `blobs` or
   `dropped_pixels`, and it may hallucinate periodic texture.
3. The third model is useful if, after per-mask-kind calibration, it improves
   CRPS/NRMSE on those hard mask kinds, and if its uncertainty identifies the
   pixels where it is unreliable. The adaptive fusion may choose it only on
   those kinds/images.

## Approved scope and data

### External training pool

Source: `data/Waals epitaxy of 2D materials&afmlevel dataset`.

- `manifest.json` has 200 records. One base record,
  `train_levelled_0250`, has no NPZ/TIFF pair. Use the 199 records whose files
  exist.
- 91 usable base maps: 55 afMLevel and 36 Rajan2025-TiSe2, all 256 x 256
  float32 height maps. The remaining 108 records are flips/crops derived from
  those parents.
- The external data is CC-BY-4.0. Provenance for the Rajan2025-TiSe2 subset is
  in the source preparation scripts under `data/data_exploration/`. Do not
  commit the data.

Do not split by file. The prepared data contains adjacent movie frames and a
near-identical image reused in two Rajan panels. Build groups first:

- afMLevel: contiguous runs of selected frame IDs are one acquisition group.
  Runs are 0095-0097, 0208-0233, 0249-0250, 1042-1048, 1158-1171, 1790-1793.
- Rajan2025-TiSe2: group by experiment panel, i.e. the parent ID up to the
  panel, so frames at different times on the same field of view stay together.
- Merge groups when their low-passed height maps have Pearson correlation
  >= 0.95. This merges the Rajan `Fig1 1c` and `Fig2 2a` panels.
- All augmentations inherit their parent's group. Never put an augmentation in
  a different split from its parent.

The resulting 17 groups are split deterministically. Validation groups are:

- the merged Rajan `Fig1 1c` + `Fig2 2a` group (10 base maps);
- afMLevel run 1042-1048 (7 base maps).

Validation uses only unflipped base maps, never the augmented copies. This
gives 17 validation base maps and 74 training base maps, plus the training
groups' augmentations. The split is written to `split.json` by the training
script and must be identical in every run.

### Official target data

`afm_height` and `topography` are loaded through `trustfill.data.load_dataset`.
Phase 1a trains on external maps only. The official images are used only for
self-supervised target evaluation, using exactly
`trustfill.calibration.samples` and the challenge's official mask shapes.

The hidden ground truth and all scoring-server error maps are never used for
training, model selection, or calibration. The official images' visible pixels
may be used for later target-domain fine-tuning only after the clean
external-only result is reported; that is phase 1b.

### Teammate models

The GP and residual U-Net implementations are not present in the repository
yet. Phase 1 cannot measure three-model complementarity. The experiment saves
predictions/checkpoints in a form that can be consumed later; phase 2 substitutes
the real teammate models with the same `Prediction(mean, std)` interface.

## U-FRIN model

### Preprocessing

For each image and mask:

1. Use only observed finite pixels. Centre by their median and use
   `max(1.4826 * MAD, (p95 - p5) / 3.2897)` as the scale, falling back to the
   standard deviation and then 1.0 for flat maps. The 5-95 % floor prevents real
   features that occupy a minority of the image from being normalised into
   extreme targets while keeping the scale independent of the hidden values.
2. Build a smooth coarse fill: pool the observed masked image and its
   availability mask to 64 x 64, normalised-convolve at low resolution,
   upsample bilinearly, and force observed pixels back to the normalised
   observations. This is a cheap local prior, not a Gaussian process.
3. Build the model input: normalised observation (0 in holes), binary mask,
   coarse fill, and a six-channel one-hot mask-kind indicator. Nine channels in
   total.

At inference, the same normalisation and coarse fill are computed from the
visible pixels. The mean is converted back to the original height scale and
the observed pixels are restored by the shared pipeline.

### Network

A compact U-Net with residual blocks and Fast Fourier Convolution (FFC) blocks
at the 128, 64 and 32 pixel scales. The 256-pixel scale stays local, which
limits CPU and GPU memory while the FFC blocks still act globally through the
FFT. The FFC block splits channels into a local 3 x 3 branch and a global real
FFT branch, applies a pointwise convolution in Fourier space, and fuses the
branches. Ratios and channel counts are configuration fields, not hard-coded in
the training loop.

The network predicts a residual over the coarse fill and a log-variance:
`mean_normalised = coarse_fill + residual`, `logvar` is clamped before use.
The model has two output channels. The mask-kind channels let it learn
different behaviour for cutoff, lakes, and the other types instead of forcing
one smoothing prior on all six.

### Uncertainty and loss

The per-pixel predictive distribution is Gaussian. Training uses a masked
beta-NLL on the missing pixels:

```
nll = 0.5 * exp(-logvar) * residual^2 + 0.5 * logvar
beta_nll = exp(beta * logvar).detach() * nll
```

with beta = 0.5, plus a small Charbonnier/L1 term for mean stability. Loss is
averaged per training image, so each image contributes equally; mask kinds are
sampled uniformly. Only missing pixels contribute. Predicted std is
`sqrt(exp(logvar))`; it must be finite and positive in the missing region.

Phase 1 predicts aleatoric uncertainty. Epistemic uncertainty from MC dropout
or an ensemble is a later ablation, not part of this milestone.

## Training protocol

- Images: external training groups, base maps plus their pre-existing
  augmentations. No official target image in phase 1a.
- Each epoch samples one mask per training image. Pick a mask kind uniformly
  from the six, then an official mask template of that kind from the two target
  datasets. Apply flip augmentation to the image. For masks, only horizontal
  flips and (for non-cutoff kinds) vertical flips; never move a cutoff mask away
  from the bottom of the scan.
- Keep the evaluation masks fixed for external validation. Use all six kinds
  for each validation base image. Early stopping and checkpoint selection use
  equal-kind external validation NLL, not target data.
- Optimiser: AdamW, learning rate 3e-4, weight decay 1e-4, cosine schedule,
  gradient clipping. Config and seed are saved with the run.
- Train long enough for convergence on the Aire GPU; the exact epoch count is
  a CLI/config value and is recorded, not silently chosen by wall clock.
- Checkpoint selection is by external validation loss. Save `best.pt` and
  `last.pt` plus a small `run_config.json`, `split.json`, and `history.csv`.
- Weights are ignored by Git. They are copied from Aire to the local ignored
  `results/` directory for inference.

### Aire execution

The repository provides:

- `environment-aire.yaml`: Python 3.13, the project dependencies, and a
  CUDA-capable PyTorch wheel. The Aire environment lives in the user's home
  directory, per ARC guidance.
- `run_train_ufrin_aire.sh`: a Slurm GPU job (`partition=gpu`, one GPU,
  a small CPU/memory request) that activates the environment, moves to the
  uploaded project, and calls the training module with scratch paths.
- A short operating note in `experiments/ufrin/README.md` covering manual
  upload, `sbatch`, and checkpoint download. The user owns the Aire account;
  the training job is launched manually, not from this laptop.

Training outputs go under `/mnt/scratch/users/<user>/trustfill/ufrin`. The job
script uses `%u`/environment variables rather than a hard-coded username. Model
weights and predictions are transferred back to the local `results/ufrin/`
directory. The code path, data path, output path, and seed are printed in the
Slurm log so a run can be reproduced.

## Evaluation

1. **External validation:** group-held-out base maps, fixed masks, all six mask
   kinds. Report NRMSE, SSIM, Pearson, Gaussian CRPS, coverage at 90 %, and
   calibration error, plus the training NLL used for early stopping.
2. **Official target self-supervised check:** use
   `trustfill.calibration.samples` with seed 0 to hide extra visible pixels on
   all `afm_height` and `topography` images. Report the same metrics per mask
   kind, with the overall mean over kinds. The hidden truth and server error
   maps are not used.
3. **Uncertainty calibration:** fit one std scale per mask kind from the target
   self-supervised predictions. Report raw and two-fold calibrated metrics
   (the latter fits on one half of the images and scores the other, using the
   existing `two_fold_calibrated_rows` protocol). Save the fitted scales and
   the sample/prediction provenance.
4. **Ablations planned before looking at target results:** FFC vs. no FFC at
   the same parameter budget, coarse fill vs. zero fill, mask-kind
   conditioning vs. none, and beta-NLL vs. a fixed-variance L1 baseline. These
   are separate runs; do not choose the reported model after inspecting target
   test metrics.
5. **Complementarity phase 2:** evaluate the real GP and residual U-Net on the
   same self-supervised samples, fit per-kind reliability weights on
   out-of-fold predictions, and report whether the third model adds value on
   `lakes`/`cutoff`. Until those models exist, do not claim a three-model gain.

## Adaptive fusion design (phase 2, after teammate models arrive)

All models expose `predict(..., info) -> Prediction(mean, std)`. For each model
and mask kind, calibrate std on held-out self-supervised samples. A mixture
weight `w_i` (non-negative, summing to 1) combines means and variances:

```
mean = sum_i w_i * mean_i
var  = sum_i w_i * (std_i^2 + (mean_i - mean)^2)
```

The second term preserves disagreement between models. Weights can start as
per-mask-kind constants, then be conditioned on mask geometry (missing
fraction, largest hole), observed roughness, and radial spectral features. The
gate is fit only on out-of-fold self-supervised predictions, with strong
regularisation because there are only 72 official AFM images. If the data
cannot support a feature-conditioned gate, report the per-kind mixture and do
not add the learned gate.

## Out of scope for this milestone

- No hidden test scoring, no training on server error maps.
- No new GP or residual U-Net implementation; those are the teammates'
  contributions.
- No full three-model fusion until their predictions exist.
- No claim that FFC improves periodic structure until the within-kind metrics
  show it.

## Success criteria

- The training code runs end-to-end on a CPU smoke test and is ready for an
  Aire GPU run.
- Aire produces a checkpoint and honest external and target self-supervised
  metrics, with all data splits and calibration scales recorded.
- The checkpoint can be loaded locally to produce an official-format
  `(mean, std)` prediction with observed pixels preserved and reasonable
  uncertainty.
- The result is reported by mask kind, especially `lakes` and `cutoff`, not
  only as an overall average.
- Phase 2 can plug in the teammates' models without rewriting U-FRIN.
