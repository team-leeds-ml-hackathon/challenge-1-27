"""Run a list of models on one or more datasets and score each on the official server.

A model is named the way the dev notebook names it:

- ``"biharmonic+distance"``: a reconstruction method paired with a UQ method,
- ``"gp"``: a joint method,
- ``"residual_learning_unet_crps"``: an ML method (trained beforehand).

Pairs and joint methods get the team calibration (one std scale per mask kind)
when ``use_calibration`` is on; ML methods scale their own std and are left
alone. By default only metrics are asked for. With ``maps_per_group`` > 0 the
server also returns error maps: they contain ground truth, so look at them
but never use them for training or tuning.

Each run writes ``results/model_analysis/<timestamp>/``:

- ``experiment_config.json``: the settings, git commit, prediction times and failures,
- ``official_scores.csv``: one row per dataset, model and mask group; ``seconds``
  is the time the model took to predict the whole dataset,
- ``<dataset>/<model>.json``: each raw server response,
- ``<dataset>/maps/<model>/``: error maps, if asked for,
- ``local_scores.csv``: the local self-supervised check, if run (see local_check.py).

The CSV is rewritten after every model, so an interrupted run keeps what it
scored; give the same folder again (``run_dir`` / ``--resume``) to carry on,
skipping what is already scored. As a script (handy for slow models such as the GP)::

    python -m trustfill.analysis.runner --models biharmonic+baseline residual_learning_unet_crps
    python -m trustfill.analysis.runner --all-ml --datasets topography afm_height
    python -m trustfill.analysis.runner --all --maps 1 --local-check     # the full comparison
    python -m trustfill.analysis.runner --all --resume results/model_analysis/20261217_150000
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
CONFIG_FILE = "experiment_config.json"
SCORE_COLUMNS = ["model", "dataset", "group", "n", *OFFICIAL_METRICS, "seconds"]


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


def all_pairs() -> list[str]:
    """Every reconstruction method paired with every UQ method, e.g. "biharmonic+distance"."""

    return [f"{reconstructor}+{uq}" for reconstructor in RECONSTRUCTORS for uq in UQ_METHODS]


def all_models() -> list[str]:
    """Every registered method that can run here: all pairs, the joint methods, and the ML
    methods whose weights are on this machine."""

    return all_pairs() + list(JOINT_METHODS) + available_ml_methods()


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
    maps_per_group: int = 0,
    run_dir: Path | None = None,
    submit: bool = True,
) -> tuple[pd.DataFrame, Path]:
    """Run and score every model on every dataset; return the score table and the run folder.

    A model that fails on a dataset (an error while running or scoring) is
    reported and skipped, so one problem doesn't lose a long run. The table
    has one row per model, dataset and group ("overall" and each mask kind).

    maps_per_group: error-map rows per mask kind, 0-3 (0 = metrics only).
        Error maps contain ground truth: look only, never train or tune on them.
    run_dir: an earlier run folder to carry on in; models already scored there are skipped.
    submit: False runs and checks every model and times it, without contacting the server.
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

    if maps_per_group not in (0, 1, 2, 3):
        raise ValueError("maps_per_group must be 0, 1, 2 or 3.")

    rows: list[dict[str, Any]] = []
    if run_dir is None:
        run_dir, timestamp = create_run_directory(results_dir)
        config: dict[str, Any] = {"timestamp": timestamp, "runtime_seconds": {}, "failed": {}}
    else:
        # Carry on in an earlier run: keep its scores and skip the models it already scored.
        run_dir = Path(run_dir)
        config = json.loads((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        timestamp = config["timestamp"]
        config["failed"] = {}   # failures are tried again
        if (run_dir / SCORES_FILE).is_file():
            rows = load_scores(run_dir).to_dict("records")
    config.update({
        "git_commit": git_commit(),
        "models": list(dict.fromkeys(config.get("models", []) + model_names)),
        "team_calibrated": [model.name for model in models if model.is_calibrated],
        "datasets": list(dict.fromkeys(config.get("datasets", []) + datasets)),
        "use_calibration": use_calibration,
        "base_seed": base_seed,
        "maps_per_group": maps_per_group,
    })
    done = {(row["dataset"], row["model"]) for row in rows}
    for dataset in datasets:
        if not (DATA_DIR / f"{dataset}.npz").is_file():
            print(f"{dataset}: downloading into {DATA_DIR} ...", flush=True)
            download_dataset(dataset)
        data, manifest = load_dataset(dataset, data_dir=DATA_DIR)
        infos = make_infos(dataset, manifest, base_seed)

        for model in models:
            key = f"{dataset}/{model.name}"
            if (dataset, model.name) in done:
                print(f"{key}: already scored, skipped", flush=True)
                continue
            try:
                started = perf_counter()
                predictions = run_method(model.predictor, data, infos, method_name=model.name)
                validate_predictions(predictions, data, name=key)
                runtime = perf_counter() - started
                if not submit:
                    print(f"{key}: ran on {len(data)} images in {runtime:.1f}s (not scored)", flush=True)
                    config["runtime_seconds"][key] = round(runtime, 1)
                    continue
                print(f"{key}: ran on {len(data)} images in {runtime:.1f}s; scoring ...", flush=True)
                result = score_official(predictions, dataset, maps_per_group=maps_per_group)
            except Exception as error:  # keep going: one failing model shouldn't stop the others
                print(f"{key}: FAILED ({type(error).__name__}: {error})", flush=True)
                config["failed"][key] = traceback.format_exc(limit=3)
                continue

            config["runtime_seconds"][key] = round(runtime, 1)
            save_official_result(result, run_dir=run_dir, dataset=dataset,
                                 reconstructor=model.reconstructor, uq=model.uq, timestamp=timestamp)
            for row in flatten_official_result(result, dataset=dataset, reconstructor=model.reconstructor,
                                               uq=model.uq, timestamp=timestamp):
                rows.append({"model": model.name, **row, "seconds": round(runtime, 1)})

            # Save after every model, so an interrupted run keeps its scores.
            scores_table(rows).to_csv(run_dir / SCORES_FILE, index=False)
            _write_config(run_dir, config)
            overall = result["overall"]
            print(f"{key}: CRPS {overall['crps']:.4f}, NRMSE {overall['nrmse']:.4f}, "
                  f"coverage_90 {overall['coverage_90']:.3f}", flush=True)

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


def error_map_files(run_dir: str | Path, dataset: str) -> dict[str, list[Path]]:
    """The saved error-map images of one dataset: {model folder name: [image files]}.

    Folder names are "<reconstruction>__<uq>", e.g. "biharmonic__distance_cal" or
    "gp__gp_cal"; ML methods repeat their name, e.g. "ufrin__ufrin". Error maps
    contain ground truth: look only.
    """

    maps_dir = Path(run_dir) / dataset / "maps"
    if not maps_dir.is_dir():
        return {}
    return {folder.name: sorted(folder.glob("*.png")) for folder in sorted(maps_dir.iterdir()) if folder.is_dir()}


def latest_run_dir(results_dir: Path = ANALYSIS_RESULTS_DIR) -> Path:
    """The most recent run folder that has scores (folders are named by timestamp)."""

    runs = sorted(path.parent for path in results_dir.glob(f"*/{SCORES_FILE}"))
    if not runs:
        raise FileNotFoundError(f"No model-analysis runs with scores in {results_dir}.")
    return runs[-1]


def _write_config(run_dir: Path, config: dict[str, Any]) -> None:
    (run_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a list of models on the official server.")
    parser.add_argument("--models", nargs="*", default=[], help="model names, e.g. biharmonic+distance gp")
    parser.add_argument("--all-pairs", action="store_true", help="add every reconstruction + UQ pair")
    parser.add_argument("--all-joint", action="store_true", help="add every joint method (e.g. gp)")
    parser.add_argument("--all-ml", action="store_true", help="add every ML method whose weights are here")
    parser.add_argument("--all", action="store_true", help="all pairs, joint methods and available ML methods")
    parser.add_argument("--datasets", nargs="+", default=["topography"], choices=DATASET_NAMES)
    parser.add_argument("--no-calibration", action="store_true", help="don't apply the team std scales")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maps", type=int, default=0, choices=[0, 1, 2, 3],
                        help="error-map rows per mask kind (0 = none). They contain ground truth: "
                             "look only, never train or tune on them")
    parser.add_argument("--resume", type=Path, help="an earlier run folder to carry on in")
    parser.add_argument("--no-submit", action="store_true", help="run and time the models without scoring")
    parser.add_argument("--local-check", action="store_true",
                        help="afterwards, run the local self-supervised check (non-ML models only)")
    args = parser.parse_args()

    names = list(args.models)
    if args.all_pairs or args.all:
        names += all_pairs()
    if args.all_joint or args.all:
        names += list(JOINT_METHODS)
    if args.all_ml or args.all:
        names += available_ml_methods()
    names = list(dict.fromkeys(names))   # drop repeats, keep the order
    _, run_dir = score_models(names, args.datasets, use_calibration=not args.no_calibration,
                              base_seed=args.seed, maps_per_group=args.maps, run_dir=args.resume,
                              submit=not args.no_submit)
    if args.local_check:
        from .local_check import local_check
        local_check(names, args.datasets, run_dir, base_seed=args.seed)


if __name__ == "__main__":
    main()
