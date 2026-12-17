"""Comparison plots for notebooks/03_model_analysis.ipynb.

Every model keeps one colour in every plot (the order it was listed in).
Heatmaps show ratios to the reference model: blue = less error than the
reference, red = more, grey = the same; the colour is on a log scale, so 0.5
and 2.0 are equally strong. Each cell is labelled with its ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from ..scoring import OFFICIAL_METRICS
from .tables import BETTER, GROUPS, metric_by_group, metric_errors, model_family, overall_table, score_by_group

# A colour-blind-checked categorical palette, used in this order.
MODEL_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
# Better than the reference (blue), the same (grey), worse (red).
RATIO_CMAP = LinearSegmentedColormap.from_list("ratio", ["#1d5fb0", "#9cc3f0", "#eeeeee", "#f3a3a3", "#c42b2c"])
RATIO_LIMIT = 4.0   # colours stop getting stronger beyond 4x better or worse
# For plots of many models: one colour per kind of method, from the same palette.
FAMILY_COLOURS = {"classical fill + std": MODEL_COLOURS[0], "Gaussian process": MODEL_COLOURS[1],
                  "U-Net": MODEL_COLOURS[2], "U-FRIN": MODEL_COLOURS[3]}
# Light (best) to dark (4x the best's error or worse), for the raw-metric heatmaps.
SHADES = LinearSegmentedColormap.from_list("shade", ["#f4f8fd", "#9dc8f7", "#338ced", "#0e3d7e"])


def model_colours(models: list[str]) -> dict[str, str]:
    """One fixed colour per model, in the order given (at most 8 models per plot)."""

    if len(models) > len(MODEL_COLOURS):
        raise ValueError(f"At most {len(MODEL_COLOURS)} models can be told apart by colour; "
                         f"plot fewer at a time (got {len(models)}).")
    return dict(zip(models, MODEL_COLOURS))


def _tidy(ax: plt.Axes, grid_axis: str) -> None:
    """Quiet axes: no top/right frame, a light grid behind the bars."""

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_overall_metrics(scores: pd.DataFrame, dataset: str, models: list[str]) -> Figure:
    """One panel per metric: every model's overall value on one dataset."""

    table = overall_table(scores, dataset).reindex([m for m in models if m in set(scores["model"])])
    colours = model_colours(models)
    fig, axes = plt.subplots(3, 3, figsize=(13, 3 * (0.8 + 0.3 * len(table))), constrained_layout=True)
    y = np.arange(len(table))[::-1]   # first model at the top

    for ax, metric in zip(axes.flat, OFFICIAL_METRICS):
        values = table[metric]
        ax.barh(y, values, height=0.7, color=[colours[m] for m in table.index], edgecolor="white", linewidth=2)
        for yi, value in zip(y, values):
            if np.isfinite(value):
                ax.annotate(f"{value:.4g}", (value, yi), xytext=(3, 0), textcoords="offset points",
                            va="center", ha="left" if value >= 0 else "right", fontsize=7, color=TEXT)
        if metric == "coverage_90":
            ax.axvline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_yticks(y, table.index)
        ax.set_title(f"{metric} ({BETTER[metric]})", fontsize=9, color=TEXT, loc="left")
        ax.margins(x=0.25)
        _tidy(ax, "x")
    fig.suptitle(f"{dataset}: overall performance of each model", fontsize=12, color=TEXT)
    return fig


def plot_metrics_by_mask(scores: pd.DataFrame, dataset: str, models: list[str]) -> Figure:
    """One panel per metric: every model's value in each mask kind (and overall), as grouped bars."""

    rows = scores[scores["dataset"] == dataset]
    present = [m for m in models if m in set(rows["model"])]
    groups = [g for g in GROUPS if g in set(rows["group"])]
    colours = model_colours(models)
    width = 0.8 / max(len(present), 1)
    x = np.arange(len(groups))

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)
    for ax, metric in zip(axes.flat, OFFICIAL_METRICS):
        values = rows.pivot(index="group", columns="model", values=metric).reindex(index=groups)
        for i, model in enumerate(present):
            ax.bar(x + (i - (len(present) - 1) / 2) * width, values[model], width=width,
                   color=colours[model], edgecolor="white", linewidth=1, label=model)
        if metric == "coverage_90":
            ax.axhline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.axvline(len(groups) - 1.5, color=GRID, linewidth=1)   # sets "overall" apart
        ax.set_xticks(x, [g.replace("_", "\n") for g in groups])
        ax.set_title(f"{metric} ({BETTER[metric]})", fontsize=9, color=TEXT, loc="left")
        _tidy(ax, "y")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(present), 4), frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: every metric by mask kind", fontsize=12, color=TEXT)
    return fig


def _ratio_heatmap(ax: plt.Axes, table: pd.DataFrame) -> plt.cm.ScalarMappable:
    """Draw a table of ratios as a log-scaled heatmap with each cell labelled."""

    log_ratio = np.log2(table.to_numpy(dtype=float))
    limit = np.log2(RATIO_LIMIT)
    image = ax.imshow(log_ratio, cmap=RATIO_CMAP, vmin=-limit, vmax=limit, aspect="auto")
    for (row, col), value in np.ndenumerate(table.to_numpy(dtype=float)):
        label = "n/a" if not np.isfinite(value) else f"{value:.2f}"
        strong = np.isfinite(value) and abs(np.log2(value)) > 0.6 * limit
        ax.text(col, row, label, ha="center", va="center", fontsize=8, color="white" if strong else TEXT)
    ax.set_xticks(range(table.shape[1]), [str(c).replace("_", "\n") for c in table.columns], fontsize=8)
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _ratio_colourbar(fig: Figure, image: plt.cm.ScalarMappable, ax: plt.Axes | np.ndarray) -> None:
    ticks = [1 / 4, 1 / 2, 1, 2, 4]
    bar = fig.colorbar(image, ax=ax, ticks=np.log2(ticks), shrink=0.8)
    bar.ax.set_yticklabels(["0.25 (better)", "0.5", "1 (same)", "2", "4 (worse)"], fontsize=8)
    bar.set_label("error ratio to the reference", fontsize=8)


def plot_model_profile(ratios: pd.DataFrame, model: str, dataset: str, reference: str) -> Figure:
    """One model's error ratio to the reference for every metric (columns) in every mask kind (rows)."""

    rows = ratios[(ratios["dataset"] == dataset) & (ratios["model"] == model)].set_index("group")
    table = rows.reindex([g for g in GROUPS if g in rows.index])[[*OFFICIAL_METRICS, "score"]]
    fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
    image = _ratio_heatmap(ax, table)
    ax.axvline(len(OFFICIAL_METRICS) - 0.5, color="white", linewidth=3)   # sets the score apart
    ax.axhline(len(table) - 1.5, color="white", linewidth=3)              # sets "overall" apart
    _ratio_colourbar(fig, image, ax)
    ax.set_title(f"{dataset}: {model} compared with {reference}", fontsize=11, color=TEXT, loc="left")
    return fig


def plot_score_by_mask(ratios: pd.DataFrame, dataset: str, models: list[str], reference: str) -> Figure:
    """Every model's score (mean error ratio over the 9 metrics) in every mask kind."""

    table = score_by_group(ratios, dataset).reindex([m for m in models if m in set(ratios["model"])])
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.5 * len(table)), constrained_layout=True)
    image = _ratio_heatmap(ax, table)
    ax.axvline(table.shape[1] - 1.5, color="white", linewidth=3)   # sets "overall" apart
    _ratio_colourbar(fig, image, ax)
    ax.set_title(f"{dataset}: score per mask kind (mean error ratio to {reference}, lower is better)",
                 fontsize=11, color=TEXT, loc="left")
    return fig


def plot_ranking(ranking_table: pd.DataFrame, models: list[str], reference: str) -> Figure:
    """Overall score of every model: one panel per dataset, plus the mean over datasets."""

    colours = model_colours(models)
    columns = list(ranking_table.columns)
    if len(columns) == 2:   # one dataset: its column and the mean are the same
        columns = columns[:1]
    order = list(ranking_table.index)   # best (lowest mean score) first
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, len(columns), figsize=(4.5 * len(columns) + 2, 1.2 + 0.5 * len(order)),
                             constrained_layout=True, squeeze=False, sharey=True)
    for ax, column in zip(axes.flat, columns):
        values = ranking_table[column]
        ax.barh(y, values, height=0.7, color=[colours[m] for m in order], edgecolor="white", linewidth=2)
        for yi, value in zip(y, values):
            if np.isfinite(value):
                ax.annotate(f"{value:.3f}", (value, yi), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT)
        ax.axvline(1.0, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.set_yticks(y, order)
        ax.set_title(column, fontsize=10, color=TEXT, loc="left")
        ax.margins(x=0.2)
        _tidy(ax, "x")
    fig.suptitle(f"Overall score (mean error ratio to {reference} over 9 metrics; lower is better, "
                 "dashed = reference)", fontsize=11, color=TEXT)
    return fig


def plot_overview(scores: pd.DataFrame, dataset: str) -> Figure:
    """Every model on one dataset, best CRPS at the top: how good is the mean (NRMSE), how good
    are mean and std together (CRPS), and how long does it take (seconds per image, log scale).
    Bars are coloured by the kind of method, so any number of models fits."""

    rows = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")]
    rows = rows.sort_values("crps", ascending=False)   # barh draws bottom-up: best ends at the top
    y = np.arange(len(rows))
    colours = [FAMILY_COLOURS[model_family(model)] for model in rows["model"]]
    panels = [("nrmse", "Mean: how close is the fill?", "NRMSE (lower is better)"),
              ("crps", "Mean and std together", "CRPS (lower is better)"),
              ("per_image", "Time", "seconds per image (log scale)")]
    rows = rows.assign(per_image=rows["seconds"] / rows["n"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 1.5 + 0.28 * len(rows)), sharey=True, constrained_layout=True)
    for ax, (column, title, label) in zip(axes, panels):
        values = rows[column].to_numpy(dtype=float)
        ax.barh(y, values, height=0.7, color=colours, edgecolor="white", linewidth=1)
        for yi, value in zip(y, values):
            if np.isfinite(value):
                text = f"{value:.2g}" if column == "per_image" else f"{value:.4f}"
                ax.annotate(text, (value, yi), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=7, color=TEXT)
        if column == "per_image":
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel(label, fontsize=8, color=TEXT_SECONDARY)
        ax.margins(x=0.2)
        _tidy(ax, "x")
    axes[0].set_yticks(y, rows["model"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in FAMILY_COLOURS.values()]
    fig.legend(handles, list(FAMILY_COLOURS), loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: every method, best CRPS at the top", fontsize=12, color=TEXT)
    return fig


def plot_metric_heatmap(scores: pd.DataFrame, dataset: str, metric: str) -> Figure:
    """One raw metric for every model (rows) in every mask kind (columns), on one dataset.

    Each cell shows the value. The shade shows how far the model is from the
    best one in that column (light = best, darkest = 4x the best's error or
    more, using the metric's error as in tables.metric_errors); the best cell
    is boxed. Works for any number of models.
    """

    table = metric_by_group(scores, dataset, metric)
    rows = scores[scores["dataset"] == dataset]
    errors = metric_errors(rows).pivot(index="model", columns="group", values=metric).reindex_like(table)
    best = errors.min(axis=0)
    shade = np.clip(np.log2(errors / best) / 2, 0, 1).to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.32 * len(table)), constrained_layout=True)
    ax.imshow(shade, cmap=SHADES, vmin=0, vmax=1, aspect="auto")
    for (row, col), value in np.ndenumerate(table.to_numpy(dtype=float)):
        label = "n/a" if not np.isfinite(value) else f"{value:.3g}"
        ax.text(col, row, label, ha="center", va="center", fontsize=7,
                color="white" if shade[row, col] > 0.6 else TEXT)
        if errors.iloc[row, col] == best.iloc[col]:
            ax.add_patch(plt.Rectangle((col - 0.45, row - 0.42), 0.9, 0.84, fill=False, edgecolor=TEXT, linewidth=1.5))
    ax.axvline(table.shape[1] - 1.5, color="white", linewidth=3)   # sets "overall" apart
    ax.set_xticks(range(table.shape[1]), [str(c).replace("_", "\n") for c in table.columns], fontsize=8)
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{dataset}: {metric} per mask kind ({BETTER[metric]}; box = best, "
                 "darker = further from the best)", fontsize=10, color=TEXT, loc="left")
    return fig


def show_error_maps(files: list, title: str) -> Figure:
    """Show saved error-map images (PNG files from the server). They contain ground truth:
    look at them, but never use them for training or tuning."""

    fig, axes = plt.subplots(len(files), 1, figsize=(14, 7 * len(files)), squeeze=False, constrained_layout=True)
    for ax, path in zip(axes.flat, files):
        ax.imshow(plt.imread(path))
        ax.set_axis_off()
    fig.suptitle(f"{title} (error maps contain ground truth: inspection only)", fontsize=11, color=TEXT)
    return fig
