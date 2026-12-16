"""
revalidate_unet_avg.py: re-chooses the epoch and std scale of a trained UNet
run with the equally weighted 9-metric score (metrics.average_score) instead
of CRPS alone. No retraining: the same training run, re-scored.

Run: `python revalidate_unet_avg.py` from any folder (takes ~15 minutes).

Steps:
1. rebuild the fixed validation samples of training (make_val_samples):
   every validation scan with each of the 6 mask types
2. score the reference (biharmonic fill + constant std) on them once
3. for every saved checkpoint of the run (results/<run_name>/checkpoints/,
   plus best_model.pt if its epoch has no checkpoint):
   a. predict mean and std once
   b. try std -> k * std for the same k grid as the CRPS calibration
      (1/4 to 8, evenly spaced in log k) and keep the k with the lowest
      average score
4. keep the checkpoint (with its k) with the lowest average score

Outputs (in results/<out_name>/, git-ignored), laid out like a training run
so residual_learning_unet_avg.py can load it the same way:
- best_model.pt         : a copy of the chosen checkpoint
- calibration.json      : the chosen epoch, std scale k, average score and
                          the 9 metrics of model and reference
- revalidation.csv      : one row per checkpoint: its best k, average score
                          and the 9 metrics at that k
- calibration_curve.csv : average score for every (checkpoint, k) tried
- val_metrics.csv       : one row per validation image, chosen model at its k

The epoch and k are chosen on the same validation samples they are scored
on, exactly as for the CRPS model, so the two can be compared fairly with
each other (both slightly flattered by it).
"""

import glob
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch

import metrics
from run_unet_training import make_val_samples, predict
from training_samples import load_frames
from unet_model import UNet, pick_device

UNET_DIR = os.path.dirname(os.path.abspath(__file__))


CONFIG = {
    "run_name": "unet_main",          # the training run to re-score (results/<run_name>/)
    "out_name": "unet_main_avg",      # where the re-chosen model goes (results/<out_name>/)
    "batch_size": 8,                  # images per forward pass
    # std scales tried, the same grid as calibrate_std in run_unet_training.py
    "std_scales": np.exp(np.linspace(np.log(0.25), np.log(8), 61)),
}


def candidate_checkpoints(run_dir):
    """Paths of every saved checkpoint, plus best_model.pt if its epoch has no checkpoint."""
    paths = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "epoch_*.pt")))
    epochs = [torch.load(p, map_location="cpu", weights_only=False)["epoch"] for p in paths]
    best_path = os.path.join(run_dir, "best_model.pt")
    if torch.load(best_path, map_location="cpu", weights_only=False)["epoch"] not in epochs:
        paths.append(best_path)
    return paths


def load_unet(path, device):
    """The (EMA) UNet saved at path, and the epoch it was saved at."""
    # weights_only=False: the file also holds the CONFIG dict; it is our own file
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = UNet(base_channels=checkpoint["config"]["base_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["epoch"]


def main(cfg=CONFIG):
    device = pick_device()
    run_dir = os.path.join(UNET_DIR, "results", cfg["run_name"])
    out_dir = os.path.join(UNET_DIR, "results", cfg["out_name"])
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # 1. the fixed validation samples, 2. the reference scored once
    val_samples = make_val_samples(load_frames("val"))
    reference_rows = metrics.score_samples(val_samples, *metrics.reference_for_samples(val_samples))
    print(f"{len(val_samples)} validation samples ready, {time.time() - t0:.0f}s")

    # 3. every checkpoint: predict once, then try every std scale k
    curve, results = [], []
    for path in candidate_checkpoints(run_dir):
        model, epoch = load_unet(path, device)
        means, stds = predict(model, val_samples, cfg, device)

        best = None
        for k in cfg["std_scales"]:
            rows = metrics.score_samples(val_samples, means, k * stds)
            score, table = metrics.average_score(rows, reference_rows)
            curve.append({"epoch": epoch, "std_scale": k, "average_score": score})
            if best is None or score < best["average_score"]:
                best = {"epoch": epoch, "checkpoint": path, "std_scale": float(k),
                        "average_score": score, "table": table, "rows": rows}
        results.append(best)
        print(f"epoch {epoch:3d}: best k {best['std_scale']:.2f}, "
              f"average score {best['average_score']:.4f}  {time.time() - t0:.0f}s")

    # 4. the checkpoint with the lowest average score
    chosen = min(results, key=lambda r: r["average_score"])
    print(f"\nChosen: epoch {chosen['epoch']}, std scale {chosen['std_scale']:.2f}, "
          f"average score {chosen['average_score']:.4f}")
    print(chosen["table"].round(4))

    # ---- Save, in the same layout as a training run ----
    shutil.copy(chosen["checkpoint"], os.path.join(out_dir, "best_model.pt"))
    pd.DataFrame(curve).to_csv(os.path.join(out_dir, "calibration_curve.csv"), index=False)
    pd.DataFrame([{"epoch": r["epoch"], "std_scale": r["std_scale"], "average_score": r["average_score"],
                   **r["table"]["model"].to_dict()} for r in results]
                 ).to_csv(os.path.join(out_dir, "revalidation.csv"), index=False)
    chosen["rows"].to_csv(os.path.join(out_dir, "val_metrics.csv"), index=False)

    calibration = {
        "std_scale": chosen["std_scale"],
        "epoch": chosen["epoch"],
        "from_run": cfg["run_name"],
        "from_checkpoint": os.path.relpath(chosen["checkpoint"], run_dir),
        "selected_on": "metrics.average_score (9 metrics, equal weight, vs biharmonic + constant std)",
        "average_score": chosen["average_score"],
        "model_metrics": chosen["table"]["model"].to_dict(),
        "reference_metrics": chosen["table"]["reference"].to_dict(),
    }
    with open(os.path.join(out_dir, "calibration.json"), "w") as f:
        json.dump(calibration, f, indent=2)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
