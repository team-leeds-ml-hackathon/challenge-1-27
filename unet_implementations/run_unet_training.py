"""
run_unet_training.py: trains the UNet (unet_model.py) to fill in missing
pixels and give a std for each, scored with Gaussian CRPS / data range.

Run: `python run_unet_training.py` from any folder (best from a terminal:
the sample-making workers can be slow to start inside Jupyter).
Edit the CONFIG block below to change the model size, epochs etc. Two
options choose which model a run makes:
- residual    : True = mean = biharmonic pre-fill + a learned correction;
                False = the UNet predicts the mean directly (same input and data)
- select_on   : how the epoch and std scale are chosen
                "crps" = lowest validation CRPS (results/<run_name>/)
                "avg"  = also re-chosen on the 9-metric average score after
                         training (revalidate_unet_avg.py), from the saved
                         checkpoints, into results/<run_name>_avg/
- save_to_models : True = copy the chosen model(s) into models/<name>/, where
                the runners (and src/trustfill/ml/) load them:
                residual -> residual_learning_unet_crps / _avg
                direct   -> direct_unet_crps / _avg
                An existing models/<name>/model.pt is never overwritten.

Data (training_samples.py): every training frame (real 'train' scans and all
challenge images, each in 4 flips) is used once per epoch, with a new random
crop and mask each time. Validation is the real 'val' scans, each with a
fixed crop and each of the 6 mask types, so the score is comparable from
epoch to epoch.

Two copies of the weights are kept:
- the trained weights, updated every step;
- the EMA weights, a running average of them:
      ema = decay * ema + (1 - decay) * weights      (after every step)
  The EMA copy is smoother, so the exact stopping epoch matters less. It is
  the one scored and saved.

Outputs (in results/<run_name>/, git-ignored):
- best_model.pt : EMA weights with the lowest validation CRPS / range,
                  plus the CONFIG needed to rebuild the model
- last_model.pt : EMA weights after the last epoch
- checkpoints/epoch_<n>.pt : EMA weights every checkpoint_every epochs, so the
                  epoch can be re-chosen later (e.g. with other metrics)
                  without retraining
- history.csv   : one row per check (every val_every epochs): training
                  loss, train-eval and validation scores, learning rate
- config.json   : the CONFIG used and the frames counts
After training, on the best model and the validation scans (for plotting,
like the dissertation: figures are made from these files, not here):
- calibration.json      : the std scale k (std -> k * std) with the lowest
                          validation CRPS, and the scores before / after it
- calibration_curve.csv : validation CRPS and coverage for every k tried
- val_metrics.csv       : one row per validation image (id, source, mask
                          type): CRPS, nRMSE, cov90, before and after scaling
- val_examples.npz      : one validation image per mask type, with input,
                          target, mask, mean and (scaled) std, in 0-1 units

Final model (CONFIG["final"] = True): retrain from scratch with the chosen
settings and epochs, with the real validation scans added to training. There
is then no validation: last_model.pt is the model to submit, and the std
scale is copied from the development run named in CONFIG["std_scale_from"].
"""

import json
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from masks import MASK_KINDS
from training_samples import load_frames, make_sample
from scipy.special import ndtr

from unet_model import UNet, crps_loss, load_unet, pick_device, samples_to_batch

UNET_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# CONFIG
# =============================================================================
CONFIG = {
    "run_name": "unet_main",    # a new name for every run, or it overwrites the old one
    "final": False,             # True: train on train + val scans, no validation (see top)
    "std_scale_from": None,     # final run only: development run whose std scale to use

    # Model
    "base_channels": 32,        # 32 = 7.8 M parameters; 64 = 31 M; 16 = 2 M
    "residual": True,           # True: mean = pre-fill + correction; False: mean predicted directly
    "select_on": "crps",        # "crps", or "avg" to also choose on the 9-metric average (see top)
    "save_to_models": False,    # True: copy the chosen model(s) to models/<name>/ (see top)

    # Training
    "epochs": 75,               # passes over the training frames (each frame once per epoch)
    "batch_size": 8,
    "lr": 1e-3,                 # Adam learning rate, lowered by a cosine schedule
    "ema_decay": 0.999,         # EMA weights: share of the old average kept each step
    "seed": 0,                  # training randomness (weights, order, crops, masks)
    "val_every": 1,             # epochs between checks of train-eval and validation
    "checkpoint_every": 5,      # epochs between saved checkpoints (~31 MB each)
    "train_eval_frames": 96,    # size of the fixed sample of training frames scored like val
    "workers": 4,               # processes making samples (crop, mask, pre-fill); 0 = none
}


# =============================================================================
# Making samples, in parallel
# =============================================================================
# The biharmonic pre-fill takes ~0.2 s per sample, so samples are made by a
# pool of worker processes. Each worker loads the frames once, then makes
# samples by index. The random generator of each sample is seeded from
# (seed, epoch, frame index), so a run gives the same samples whatever the
# number of workers.
# Each worker is limited to one maths thread: otherwise every worker starts
# one thread per core and they fight over the cores (measured: 46x slower).
WORKER_FRAMES = None


def start_worker(split_names):
    global WORKER_FRAMES
    threadpool_limits(1)
    WORKER_FRAMES = []
    for name in split_names:
        WORKER_FRAMES += load_frames(name)


def sample_by_index(job):
    index, seed = job
    return make_sample(WORKER_FRAMES[index], np.random.default_rng(seed))


def make_samples(pool, indices, seeds):
    """Samples for the given frame indices (in that order), one seed each."""
    jobs = list(zip(indices, seeds))
    if pool is None:
        return [sample_by_index(job) for job in jobs]
    return pool.map(sample_by_index, jobs, chunksize=4)


# =============================================================================
# Scoring
# =============================================================================
def make_val_samples(val_frames):
    """
    The fixed validation samples: every validation scan with each of the 6
    mask types, from fixed seeds, so they are the same every epoch and every
    run (and can be rebuilt exactly later, e.g. to re-score checkpoints).
    """
    return [make_sample(frame, np.random.default_rng([12345, i, k]), kind)
            for i, frame in enumerate(val_frames) for k, kind in enumerate(MASK_KINDS)]


def predict(model, samples, cfg, device):
    """Run the model on a list of samples. Returns (mean, std), each (N, H, W), in 0-1 units."""
    model.eval()
    means, stds = [], []
    with torch.no_grad():
        for start in range(0, len(samples), cfg["batch_size"]):
            x, _, _, _ = samples_to_batch(samples[start:start + cfg["batch_size"]], device)
            mean, std = model(x)
            means.append(mean[:, 0].cpu().numpy())
            stds.append(std[:, 0].cpu().numpy())
    return np.concatenate(means), np.concatenate(stds)


def gaussian_crps_np(error, std):
    """Gaussian CRPS per pixel, the same formula as unet_model.gaussian_crps (numpy version)."""
    z = error / std
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return std * (z * (2 * ndtr(z) - 1) + 2 * density - 1 / np.sqrt(np.pi))


def score_images(samples, means, stds, std_scale=1.0):
    """
    One row per image, on its scored (newly hidden) pixels, with std -> std_scale * std:
        crps   = mean Gaussian CRPS / data range       (the server's metric)
        nrmse  = sqrt(mean (truth - mean)^2) / data range
        cov90  = share of pixels with |truth - mean| <= 1.645 std   (ideal 0.90)
    data range = max - min of the image's known true pixels, as the server uses.
    Targets are 0-1 normalised, so these equal the server's numbers in nm.
    """
    rows = []
    for sample, mean, std in zip(samples, means, stds):
        scored = sample["loss_mask"]
        if not scored.any():
            continue
        data_range = np.nanmax(sample["target"]) - np.nanmin(sample["target"])
        error = sample["target"][scored] - mean[scored]
        std_here = std_scale * std[scored]
        rows.append({
            "id": sample["id"], "source": sample["source"], "mask_kind": sample["mask_kind"],
            "crps": gaussian_crps_np(error, std_here).mean() / data_range,
            "nrmse": np.sqrt(np.mean(error**2)) / data_range,
            "cov90": np.mean(np.abs(error) <= 1.645 * std_here),
        })
    return pd.DataFrame(rows)


def evaluate(model, samples, cfg, device):
    """
    Mean CRPS, nRMSE and cov90 over the images (score_images). The SAME
    function is used for the train-eval set and for validation, so the gap
    between the two is purely overfitting.
    """
    means, stds = predict(model, samples, cfg, device)
    scores = score_images(samples, means, stds)
    return scores["crps"].mean(), scores["nrmse"].mean(), scores["cov90"].mean()


def calibrate_std(samples, means, stds):
    """
    Std scaling: try std -> k * std for k from 1/4 to 8 (evenly spaced in log k)
    and keep the k with the lowest mean validation CRPS / range. CRPS punishes a
    std that is too narrow and one that is too wide, so this also brings the
    coverage close to its target. Returns (best k, curve with one row per k).
    """
    curve = []
    for k in np.exp(np.linspace(np.log(0.25), np.log(8), 61)):
        scores = score_images(samples, means, stds, std_scale=k)
        curve.append({"std_scale": k, "val_crps": scores["crps"].mean(), "val_cov90": scores["cov90"].mean()})
    curve = pd.DataFrame(curve)
    return float(curve.loc[curve["val_crps"].idxmin(), "std_scale"]), curve


def save_to_models(run_dir, model_name):
    """
    Copy a run's chosen model into models/<model_name>/ as model.pt and
    calibration.json, the layout the runners load. Never overwrites a model.
    """
    model_dir = os.path.join(UNET_DIR, "models", model_name)
    if os.path.exists(os.path.join(model_dir, "model.pt")):
        print(f"Not copied: models/{model_name}/model.pt already exists (move it away first)")
        return
    os.makedirs(model_dir, exist_ok=True)
    shutil.copy(os.path.join(run_dir, "best_model.pt"), os.path.join(model_dir, "model.pt"))
    shutil.copy(os.path.join(run_dir, "calibration.json"), os.path.join(model_dir, "calibration.json"))
    print(f"Copied {os.path.basename(run_dir)} to models/{model_name}/")


# =============================================================================
# Main
# =============================================================================
def main(cfg=CONFIG):
    if cfg["select_on"] not in ("crps", "avg"):
        raise ValueError(f"select_on must be 'crps' or 'avg', not {cfg['select_on']!r}")
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = pick_device()
    print(f"Device: {device}")

    out_dir = os.path.join(UNET_DIR, "results", cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)

    # ---- Data ----
    # Frames in one list: training frames first, then validation frames.
    # For the final model the validation scans are trained on too (4 flips).
    if cfg["final"]:
        split_names = ["train", "val"]
        train_frames = load_frames("train") + load_frames("val")
        val_frames = []
    else:
        split_names = ["train"]
        train_frames = load_frames("train")
        val_frames = load_frames("val")
    n_train = len(train_frames)

    # Workers know the training frames; validation samples are made once, here
    pool = Pool(cfg["workers"], initializer=start_worker, initargs=(split_names,)) if cfg["workers"] else None
    if pool is None:
        start_worker(split_names)
    val_samples = make_val_samples(val_frames)

    # Train-eval set: a fixed sample of TRAINING frames with fixed crops and
    # masks, scored exactly like validation
    train_eval_index = np.sort(rng.choice(n_train, size=min(cfg["train_eval_frames"], n_train), replace=False))
    train_eval_samples = make_samples(pool, train_eval_index, [[54321, int(i)] for i in train_eval_index])
    print(f"Frames: train {n_train}, train-eval {len(train_eval_samples)}, val {len(val_samples)}")

    # ---- Model, EMA copy, optimiser ----
    model = UNet(base_channels=cfg["base_channels"], residual=cfg["residual"]).to(device)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema_decay"]))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UNet with {n_params / 1e6:.2f} M parameters, residual={cfg['residual']}")

    # Adam adjusts each weight using a running estimate of its gradient;
    # lr sets the step size. Cosine schedule: lr decays smoothly from lr to
    # ~0 over the epochs, big steps early, fine-tuning late.
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg["epochs"])

    def save(name, epoch):
        path = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"state_dict": ema_model.module.state_dict(), "config": cfg, "epoch": epoch}, path)

    # ---- Training loop ----
    # One epoch = one pass over every training frame, in a new random order,
    # each with a new crop and mask. Every val_every epochs the EMA model is
    # scored and one row is added to history.csv (saved every time, so the
    # loss curve can be plotted mid-training).
    history = []
    best_val = np.inf
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        lr = optimiser.param_groups[0]["lr"]          # learning rate used this epoch
        order = rng.permutation(n_train)
        samples = make_samples(pool, order, [[cfg["seed"], epoch, int(i)] for i in order])

        running = 0.0                                  # sum of the training loss this epoch
        for start in range(0, n_train, cfg["batch_size"]):
            batch = samples[start:start + cfg["batch_size"]]
            x, target, loss_mask, data_range = samples_to_batch(batch, device)

            mean, std = model(x)                                        # 1. forward pass
            loss = crps_loss(mean, std, target, loss_mask, data_range)  # 2. how wrong is it?
            optimiser.zero_grad()                                       # 3. clear old gradients
            loss.backward()                                             # 4. backprop
            optimiser.step()                                            # 5. nudge weights downhill
            ema_model.update_parameters(model)                          # 6. update the EMA average

            running += loss.item() * len(batch)
        scheduler.step()                               # lower the learning rate once per epoch
        train_loss = running / n_train                 # mean CRPS / range over this epoch's samples

        # every checkpoint_every epochs: keep these EMA weights too
        if epoch % cfg["checkpoint_every"] == 0:
            save(os.path.join("checkpoints", f"epoch_{epoch:03d}.pt"), epoch)

        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            # train-eval and validation, scored the same way, on the EMA weights
            train_eval_crps, train_eval_nrmse, train_eval_cov90 = evaluate(ema_model, train_eval_samples, cfg, device)
            if val_samples:
                val_crps, val_nrmse, val_cov90 = evaluate(ema_model, val_samples, cfg, device)
            else:
                val_crps = val_nrmse = val_cov90 = np.nan

            # keep the EMA weights with the lowest validation CRPS / range
            is_best = bool(val_samples) and val_crps < best_val
            if is_best:
                best_val = val_crps
                save("best_model.pt", epoch)

            history.append({
                "epoch": epoch,
                "train_loss_crps": train_loss,
                "train_eval_crps": train_eval_crps,
                "val_crps": val_crps,
                "train_eval_nrmse": train_eval_nrmse,
                "val_nrmse": val_nrmse,
                "train_eval_cov90": train_eval_cov90,
                "val_cov90": val_cov90,
                "lr": lr,
                "is_best": is_best,
            })
            pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
            print(f"epoch {epoch:4d}  loss {train_loss:.4f}  "
                  f"train-eval CRPS {train_eval_crps:.4f}  val CRPS {val_crps:.4f}  "
                  f"val nRMSE {val_nrmse:.4f}  val cov90 {val_cov90:.2f}  "
                  f"{time.time() - t0:.0f}s")

    save("last_model.pt", cfg["epochs"])
    if pool is not None:
        pool.close()

    # ---- Std scaling, and the data for the plots ----
    if cfg["final"]:
        # No validation in the final run: use the development run's std scale
        with open(os.path.join(UNET_DIR, "results", cfg["std_scale_from"], "calibration.json")) as f:
            calibration = {**json.load(f), "copied_from": cfg["std_scale_from"]}
    else:
        # The best (EMA) model on the validation scans
        best, _ = load_unet(os.path.join(out_dir, "best_model.pt"), device)
        means, stds = predict(best, val_samples, cfg, device)
        std_scale, curve = calibrate_std(val_samples, means, stds)
        curve.to_csv(os.path.join(out_dir, "calibration_curve.csv"), index=False)

        # One row per validation image, before and after the std scaling
        before = score_images(val_samples, means, stds)
        after = score_images(val_samples, means, stds, std_scale)
        before[["crps_scaled", "cov90_scaled"]] = after[["crps", "cov90"]]
        before.to_csv(os.path.join(out_dir, "val_metrics.csv"), index=False)

        calibration = {"std_scale": std_scale,
                       "val_crps_before": before["crps"].mean(), "val_crps_after": after["crps"].mean(),
                       "val_cov90_before": before["cov90"].mean(), "val_cov90_after": after["cov90"].mean()}
        print(f"std scale {std_scale:.2f}: val CRPS {calibration['val_crps_before']:.4f} -> "
              f"{calibration['val_crps_after']:.4f}, cov90 {calibration['val_cov90_before']:.2f} -> "
              f"{calibration['val_cov90_after']:.2f}")

        # One validation image per mask type, for example figures
        examples = {}
        for i, sample in enumerate(val_samples):
            kind = sample["mask_kind"]
            if kind in examples:
                continue
            examples[kind] = i
        np.savez_compressed(
            os.path.join(out_dir, "val_examples.npz"),
            **{f"{kind}__{name}": array
               for kind, i in examples.items()
               for name, array in [("input", val_samples[i]["input"]), ("target", val_samples[i]["target"]),
                                   ("mask", val_samples[i]["mask"]), ("loss_mask", val_samples[i]["loss_mask"]),
                                   ("mean", means[i]), ("std", std_scale * stds[i])]},
            ids=np.array([f"{kind}: {val_samples[i]['id']}" for kind, i in examples.items()]))

    with open(os.path.join(out_dir, "calibration.json"), "w") as f:
        json.dump(calibration, f, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**cfg, "n_train_frames": n_train, "n_val_frames": len(val_samples),
                   "best_val_crps": best_val if val_samples else None}, f, indent=2)
    print(f"\nSaved results to {out_dir}")

    # ---- Optional: re-choose the epoch and std scale on the 9-metric average ----
    if cfg["select_on"] == "avg" and not cfg["final"]:
        import revalidate_unet_avg      # imported here, not at the top: it imports this file
        revalidate_unet_avg.main({**revalidate_unet_avg.CONFIG,
                                  "run_name": cfg["run_name"], "out_name": cfg["run_name"] + "_avg"})

    # ---- Optional: copy the chosen model(s) to models/, where the runners load them ----
    if cfg["save_to_models"] and not cfg["final"]:
        prefix = "residual_learning_unet" if cfg["residual"] else "direct_unet"
        save_to_models(out_dir, prefix + "_crps")
        if cfg["select_on"] == "avg":
            save_to_models(out_dir + "_avg", prefix + "_avg")
    return ema_model, pd.DataFrame(history)


if __name__ == "__main__":
    main()
