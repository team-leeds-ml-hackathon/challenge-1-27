"""Local self-supervised check: score models without the server.

Extra visible pixels are hidden on purpose (the same samples as calibration,
see trustfill.calibration.samples), each model fills them, and its mean and
std are scored against the pixels we hid. No hidden ground truth and no server
output is involved. The std scales are fitted on one half of the images and
scored on the other (two_fold_calibrated_rows), so calibration can't flatter a
model by being scored on its own images.

ML methods are left out: they were trained on the challenge images, so this
check would flatter them. Compare them with the server scores instead.

Writes ``local_scores.csv`` into the run folder (one row per dataset, model and
mask kind, plus "overall"), after every model, and skips models already in it.
Run it through the runner (``--local-check``) or on its own::

    python -m trustfill.analysis.local_check results/model_analysis/20261217_150000 --models biharmonic+baseline gp
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from .. import ML_METHODS
from ..calibration.calibrate import make_samples, predict_samples
from ..data import DATASET_NAMES
from ..interface import MASK_KINDS
from ..local_scoring import image_fold, summarise, two_fold_calibrated_rows
from .runner import resolve_model

LOCAL_SCORES_FILE = "local_scores.csv"


def local_check(
    model_names: list[str],
    datasets: list[str],
    run_dir: str | Path,
    *,
    samples_per_kind: int | None = None,
    base_seed: int = 0,
) -> pd.DataFrame:
    """Run the local check for every non-ML model on every dataset; return all local scores.

    samples_per_kind: use only this many samples per mask kind (half from each
        fold), for a quicker, rougher check. None uses all of them.
    """

    path = Path(run_dir) / LOCAL_SCORES_FILE
    tables = [pd.read_csv(path)] if path.is_file() else []
    done = set(zip(tables[0]["dataset"], tables[0]["model"])) if tables else set()

    for dataset in datasets:
        samples = None   # made once per dataset, only if a model needs them
        for name in model_names:
            if name in ML_METHODS:
                continue   # trained on the challenge images: the local check would flatter it
            if (dataset, name) in done:
                print(f"local {dataset}/{name}: already checked, skipped", flush=True)
                continue
            try:
                if samples is None:
                    samples = make_samples([dataset], seed=base_seed)
                    if samples_per_kind is not None:
                        samples = _fewer_samples(samples, samples_per_kind)
                # The raw model: two_fold_calibrated_rows fits its std scales itself.
                predictor = resolve_model(name, use_calibration=False).predictor
                started = perf_counter()
                predictions = predict_samples(predictor, samples, method_name=name)
                table = summarise(two_fold_calibrated_rows(samples, predictions)).reset_index()
            except Exception as error:   # keep going: one failing model shouldn't stop the others
                print(f"local {dataset}/{name}: FAILED ({type(error).__name__}: {error})", flush=True)
                continue
            table.insert(0, "model", name)
            table.insert(0, "dataset", dataset)
            tables.append(table)
            pd.concat(tables, ignore_index=True).to_csv(path, index=False)   # save after every model
            overall = table[table["mask_kind"] == "overall"].iloc[0]
            print(f"local {dataset}/{name}: {len(samples)} samples in {perf_counter() - started:.0f}s, "
                  f"CRPS {overall['crps']:.4f}", flush=True)

    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def load_local_scores(run_dir: str | Path) -> pd.DataFrame:
    """The local check of an earlier run (an empty table if it wasn't run)."""

    path = Path(run_dir) / LOCAL_SCORES_FILE
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def _fewer_samples(samples: list, per_kind: int) -> list:
    """Keep per_kind samples of each mask kind, half from each fold (the 2-fold check needs both)."""

    kept = []
    for kind in MASK_KINDS:
        for fold in (0, 1):
            matching = [s for s in samples if s.info.mask_kind == kind and image_fold(s.info.image_id) == fold]
            kept += matching[: per_kind // 2]
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Local self-supervised check of non-ML models.")
    parser.add_argument("run_dir", type=Path, help="the run folder to write local_scores.csv into")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="+", default=["topography"], choices=DATASET_NAMES)
    parser.add_argument("--samples-per-kind", type=int, default=None, help="default: all samples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    local_check(args.models, args.datasets, args.run_dir, samples_per_kind=args.samples_per_kind,
                base_seed=args.seed)


if __name__ == "__main__":
    main()
