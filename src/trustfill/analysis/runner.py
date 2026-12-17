"""Run a list of models on one or more datasets and score each on the official server.

A model is named the way the dev notebook names it:

- ``"biharmonic+distance"``: a reconstruction method paired with a UQ method,
- ``"gp"``: a joint method,
- ``"residual_learning_unet_crps"``: an ML method (trained beforehand).

Pairs and joint methods get the team calibration (one std scale per mask kind)
when ``use_calibration`` is on; ML methods scale their own std and are left
alone. Only metrics are asked for (no error maps), so nothing returned by the
server holds ground truth.

Each run writes ``results/model_analysis/<timestamp>/``:

- ``experiment_config.json``: the settings and git commit,
- ``official_scores.csv``: one row per dataset, model and mask group,
- ``<dataset>/<model>.json``: each raw server response.

The CSV is rewritten after every model, so an interrupted run keeps what it
scored. As a script (handy for slow models such as the GP)::

    python -m trustfill.analysis.runner --models biharmonic+baseline residual_learning_unet_crps
    python -m trustfill.analysis.runner --all-ml --datasets topography afm_height
"""

from __future__ import annotations

import argparse
import importlib
import json
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from .. import JOINT_METHODS, ML_METHODS, RECONSTRUCTORS, UQ_METHODS
from ..calibration.calibrate import load_calibration_file, load_scale_per_kind
from ..data import DATA_DIR, DATASET_NAMES, REPO_ROOT, load_dataset
from ..interface import Prediction, make_infos
from ..pipeline import calibrated, pair, run_method
from ..scoring import (
    OFFICIAL_METRICS,
    create_run_directory,
    download_dataset,
    flatten_official_result,
    git_commit,
    save_official_result,
    score_official,
    validate_predictions,
)

ANALYSIS_RESULTS_DIR = REPO_ROOT / "results" / "model_analysis"
SCORES_FILE = "official_scores.csv"
SCORE_COLUMNS = ["model", "dataset", "group", "n", *OFFICIAL_METRICS]


@dataclass
class Model:
    """One model ready to run: its name, its predictor and how results label it."""

    name: str                           # as given, e.g. "biharmonic+distance"
    predictor: Callable[..., Prediction]
    reconstructor: str                  # results columns, as in the dev notebook
    uq: str
    is_calibrated: bool                 # True if the team std scales were applied


def available_ml_methods() -> list[str]:
    """The ML methods whose trained weights are on this machine."""

    return [
        name for name, predict in ML_METHODS.items()
        if importlib.import_module(predict.__module__).is_available()
    ]


def resolve_model(name: str, *, use_calibration: bool = True) -> Model:
    """Turn a model name into a predictor, with the team calibration if asked for."""

    calibrations = load_calibration_file()["calibrations"] if use_calibration else {}

    if name in ML_METHODS:
        if name not in available_ml_methods():
            raise ValueError(f"{name}: its trained weights (or torch) are not on this machine.")
        # ML methods apply their own std scaling.
        return Model(name, ML_METHODS[name], reconstructor=name, uq=name, is_calibrated=False)

    if name in JOINT_METHODS:
        predictor, reconstructor, uq = JOINT_METHODS[name], name, name
    elif "+" in name:
        reconstructor, uq = name.split("+", 1)
        if reconstructor not in RECONSTRUCTORS or uq not in UQ_METHODS:
            raise ValueError(
                f"Unknown pair {name!r}: expected <reconstruction>+<uq> with a reconstruction "
                f"from {sorted(RECONSTRUCTORS)} and a UQ method from {sorted(UQ_METHODS)}."
            )
        predictor = pair(RECONSTRUCTORS[reconstructor], UQ_METHODS[uq])
    else:
        raise ValueError(
            f"Unknown model {name!r}. Use a pair such as 'biharmonic+distance', a joint method "
            f"from {sorted(JOINT_METHODS)} or an ML method from {sorted(ML_METHODS)}."
        )

    if not use_calibration:
        return Model(name, predictor, reconstructor, uq, is_calibrated=False)
    if name not in calibrations:
        raise ValueError(f"No calibration for {name!r}. Fit it with python -m trustfill.calibration.calibrate, "
                         "or set use_calibration=False.")
    predictor = calibrated(predictor, load_scale_per_kind(name))
    return Model(name, predictor, reconstructor, f"{uq}+cal", is_calibrated=True)


def score_models(
    model_names: list[str],
    datasets: list[str],
    *,
    use_calibration: bool = True,
    base_seed: int = 0,
    results_dir: Path = ANALYSIS_RESULTS_DIR,
) -> tuple[pd.DataFrame, Path]:
    """Run and score every model on every dataset; return the score table and the run folder.

    A model that fails on a dataset (an error while running or scoring) is
    reported and skipped, so one problem doesn't lose a long run. The table
    has one row per model, dataset and group ("overall" and each mask kind).
    """

    if not model_names:
        raise ValueError("No models given.")
    if len(model_names) != len(set(model_names)):
        raise ValueError("The model list has duplicates.")
    unknown = [dataset for dataset in datasets if dataset not in DATASET_NAMES]
    if unknown:
        raise ValueError(f"Unknown dataset(s) {unknown}; expected names from {list(DATASET_NAMES)}.")

    # Resolve every name first, so a typo stops the run before any scoring.
    models = [resolve_model(name, use_calibration=use_calibration) for name in model_names]

    run_dir, timestamp = create_run_directory(results_dir)
    config: dict[str, Any] = {
        "timestamp": timestamp,
        "git_commit": git_commit(),
        "models": model_names,
        "team_calibrated": [model.name for model in models if model.is_calibrated],
        "datasets": datasets,
        "use_calibration": use_calibration,
        "base_seed": base_seed,
        "maps_per_group": 0,
        "runtime_seconds": {},
        "failed": {},
    }

    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        if not (DATA_DIR / f"{dataset}.npz").is_file():
            print(f"{dataset}: downloading into {DATA_DIR} ...", flush=True)
            download_dataset(dataset)
        data, manifest = load_dataset(dataset, data_dir=DATA_DIR)
        infos = make_infos(dataset, manifest, base_seed)

        for model in models:
            key = f"{dataset}/{model.name}"
            try:
                started = perf_counter()
                predictions = run_method(model.predictor, data, infos, method_name=model.name)
                validate_predictions(predictions, data, name=key)
                runtime = perf_counter() - started
                print(f"{key}: ran on {len(data)} images in {runtime:.1f}s; scoring ...", flush=True)
                result = score_official(predictions, dataset, maps_per_group=0)
            except Exception as error:  # keep going: one failing model shouldn't stop the others
                print(f"{key}: FAILED ({type(error).__name__}: {error})", flush=True)
                config["failed"][key] = traceback.format_exc(limit=3)
                continue

            config["runtime_seconds"][key] = round(runtime, 1)
            save_official_result(result, run_dir=run_dir, dataset=dataset,
                                 reconstructor=model.reconstructor, uq=model.uq, timestamp=timestamp)
            for row in flatten_official_result(result, dataset=dataset, reconstructor=model.reconstructor,
                                               uq=model.uq, timestamp=timestamp):
                rows.append({"model": model.name, **row})

            # Save after every model, so an interrupted run keeps its scores.
            scores_table(rows).to_csv(run_dir / SCORES_FILE, index=False)
            _write_config(run_dir, config)

    _write_config(run_dir, config)
    scores = scores_table(rows)
    scores.to_csv(run_dir / SCORES_FILE, index=False)
    print(f"Results: {run_dir}")
    return scores, run_dir


def scores_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The score rows as a table with the standard columns."""

    return pd.DataFrame(rows).reindex(columns=SCORE_COLUMNS)


def load_scores(run_dir: str | Path) -> pd.DataFrame:
    """Load the scores of an earlier run, e.g. results/model_analysis/20261217_101500."""

    return pd.read_csv(Path(run_dir) / SCORES_FILE)


def latest_run_dir(results_dir: Path = ANALYSIS_RESULTS_DIR) -> Path:
    """The most recent run folder that has scores (folders are named by timestamp)."""

    runs = sorted(path.parent for path in results_dir.glob(f"*/{SCORES_FILE}"))
    if not runs:
        raise FileNotFoundError(f"No model-analysis runs with scores in {results_dir}.")
    return runs[-1]


def _write_config(run_dir: Path, config: dict[str, Any]) -> None:
    (run_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a list of models on the official server.")
    parser.add_argument("--models", nargs="*", default=[], help="model names, e.g. biharmonic+distance gp")
    parser.add_argument("--all-ml", action="store_true", help="add every ML method whose weights are here")
    parser.add_argument("--datasets", nargs="+", default=["topography"], choices=DATASET_NAMES)
    parser.add_argument("--no-calibration", action="store_true", help="don't apply the team std scales")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    names = list(args.models)
    if args.all_ml:
        names += [name for name in available_ml_methods() if name not in names]
    score_models(names, args.datasets, use_calibration=not args.no_calibration, base_seed=args.seed)


if __name__ == "__main__":
    main()
