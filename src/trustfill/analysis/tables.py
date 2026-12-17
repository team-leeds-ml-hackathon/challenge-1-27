"""Comparison tables built from the score table of trustfill.analysis.runner.

The 9 server metrics point different ways (lower, higher or "close to 0.90"
is better), so each is first turned into an *error* where 0 is perfect:

    nrmse, nmae, crps, calib_error : as they are
    psnr                           : 10^(-psnr / 20)  (an RMSE / range; +6 dB halves it)
    ssim, pearson, unc_err_corr    : 1 - value        (1 is perfect)
    coverage_90                    : |value - 0.90|

Each error is then divided by the reference model's error on the same dataset
and mask group: a ratio of 0.8 means 20 % less error than the reference. The
*score* is the mean ratio over the 9 metrics, every metric weighted equally;
1.0 is as good as the reference, lower is better. This is the same score as
``average_score`` in residual_learning/metrics.py, which chose the UNet "avg"
models. coverage_90 and calib_error errors are floored at 0.01, so being a
hair closer to perfect than the reference doesn't give a huge ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import JOINT_METHODS
from ..interface import MASK_KINDS
from ..scoring import OFFICIAL_METRICS

GROUPS = [*MASK_KINDS, "overall"]
ERROR_FLOOR = {"coverage_90": 0.01, "calib_error": 0.01}

# How to read each raw metric, for plot titles.
BETTER = {
    "nrmse": "lower is better",
    "nmae": "lower is better",
    "psnr": "higher is better",
    "ssim": "higher is better",
    "pearson": "higher is better",
    "crps": "lower is better",
    "calib_error": "lower is better",
    "coverage_90": "best at 0.90",
    "unc_err_corr": "higher is better",
}


def metric_errors(scores: pd.DataFrame) -> pd.DataFrame:
    """The same table with each metric turned into an error (0 = perfect), floors applied."""

    errors = scores.copy()
    errors["psnr"] = 10 ** (-scores["psnr"] / 20)
    for metric in ["ssim", "pearson", "unc_err_corr"]:
        errors[metric] = 1 - scores[metric]
    errors["coverage_90"] = (scores["coverage_90"] - 0.90).abs()
    for metric, floor in ERROR_FLOOR.items():
        errors[metric] = errors[metric].clip(lower=floor)
    return errors


def ratios_to_reference(scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Each model's error divided by the reference's, per dataset and group, plus the mean "score".

    Returns one row per model, dataset and group with a ratio column per
    metric and "score" (their mean; a metric the server left undefined,
    e.g. a NaN correlation, is left out of that mean).
    """

    if reference not in set(scores["model"]):
        raise ValueError(f"The reference {reference!r} is not among the scored models: {sorted(set(scores['model']))}.")

    errors = metric_errors(scores).set_index(["dataset", "group", "model"])[OFFICIAL_METRICS]
    reference_errors = errors.xs(reference, level="model")   # indexed by (dataset, group)
    # Line up the reference's row of the same dataset and group with every model's row, then divide.
    matching_reference = reference_errors.reindex(errors.index.droplevel("model"))
    ratios = errors / matching_reference.to_numpy()
    ratios = ratios.replace([np.inf, -np.inf], np.nan)
    ratios["score"] = ratios[OFFICIAL_METRICS].mean(axis=1, skipna=True)
    return ratios.reset_index()


def overall_table(scores: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """The raw overall metrics of every model on one dataset (models as rows)."""

    rows = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")]
    return rows.set_index("model")[OFFICIAL_METRICS]


def score_by_group(ratios: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """The score of every model (rows) in every mask group (columns), on one dataset."""

    table = ratios[ratios["dataset"] == dataset].pivot(index="model", columns="group", values="score")
    return table.reindex(columns=[group for group in GROUPS if group in table.columns])


def ranking(ratios: pd.DataFrame) -> pd.DataFrame:
    """Overall score of every model on every dataset, plus their mean, best first."""

    overall = ratios[ratios["group"] == "overall"].pivot(index="model", columns="dataset", values="score")
    overall["mean over datasets"] = overall.mean(axis=1)
    return overall.sort_values("mean over datasets")


def model_family(model: str) -> str:
    """The kind of method, for grouping and colouring: classical, Gaussian process, U-Net or U-FRIN."""

    if "+" in model:
        return "classical fill + std"
    if model in JOINT_METHODS:
        return "Gaussian process"
    if "ufrin" in model:
        return "U-FRIN"
    return "U-Net"


def metric_by_group(scores: pd.DataFrame, dataset: str, metric: str) -> pd.DataFrame:
    """One raw metric for every model (rows) in every mask group (columns), on one dataset,
    best overall first (for coverage_90, closest to 0.90 first)."""

    rows = scores[scores["dataset"] == dataset]
    table = rows.pivot(index="model", columns="group", values=metric)
    table = table.reindex(columns=[group for group in GROUPS if group in table.columns])
    # Sort by the metric's error (0 = perfect), which points the same way for every metric.
    order = metric_errors(rows[rows["group"] == "overall"]).set_index("model")[metric]
    return table.reindex(order.sort_values().index)


def speed_table(scores: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Each model's prediction time next to its main overall scores, on one dataset, best CRPS first.

    seconds: time to predict the whole dataset on the machine that ran it (one
    laptop; ML methods on its GPU when there is one). Compare orders of
    magnitude, not small differences.
    """

    rows = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")].set_index("model")
    table = pd.DataFrame({
        "family": [model_family(model) for model in rows.index],
        "seconds": rows["seconds"],
        "seconds per image": rows["seconds"] / rows["n"],
        "nrmse": rows["nrmse"],
        "crps": rows["crps"],
        "coverage_90": rows["coverage_90"],
        "calib_error": rows["calib_error"],
    }, index=rows.index)
    return table.sort_values("crps")


def best_by_group(scores: pd.DataFrame, dataset: str, ratios: pd.DataFrame | None = None) -> pd.DataFrame:
    """For each mask group, which model does best on each of the main measures (one dataset).

    Columns: the best mean (lowest nrmse), the best mean + std together (lowest
    crps), the coverage closest to 0.90, the lowest calib_error, the highest
    unc_err_corr and, if ratios are given, the best 9-metric score. Each cell
    is "model (value)". This only lists the evidence; it doesn't make a choice.
    """

    rows = scores[scores["dataset"] == dataset]
    errors = metric_errors(rows)
    measures = [("best mean (nrmse)", "nrmse"), ("best mean + std (crps)", "crps"),
                ("coverage closest to 0.90", "coverage_90"), ("lowest calib_error", "calib_error"),
                ("highest unc_err_corr", "unc_err_corr")]
    table = {}
    for group in [g for g in GROUPS if g in set(rows["group"])]:
        in_group = rows["group"] == group
        cells = {}
        for label, metric in measures:
            best = errors[in_group][metric].idxmin()   # the smallest error is the best
            cells[label] = f"{rows.loc[best, 'model']} ({rows.loc[best, metric]:.4g})"
        if ratios is not None:
            group_scores = ratios[(ratios["dataset"] == dataset) & (ratios["group"] == group)]
            best = group_scores["score"].idxmin()
            cells["best 9-metric score"] = f"{group_scores.loc[best, 'model']} ({group_scores.loc[best, 'score']:.3f})"
        table[group] = cells
    return pd.DataFrame(table).T


def local_vs_server(scores: pd.DataFrame, local: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Overall CRPS from the local self-supervised check next to the server's, for the models
    that have both (one dataset). If the two rank the models alike, the local check can be
    trusted for tuning without the server."""

    server = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")].set_index("model")["crps"]
    mine = local[(local["dataset"] == dataset) & (local["mask_kind"] == "overall")].set_index("model")["crps"]
    both = pd.DataFrame({"local crps (2-fold)": mine, "server crps": server}).dropna()
    both["local rank"] = both["local crps (2-fold)"].rank().astype(int)
    both["server rank"] = both["server crps"].rank().astype(int)
    return both.sort_values("server crps")
