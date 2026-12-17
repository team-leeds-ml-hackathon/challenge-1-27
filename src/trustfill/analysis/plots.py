"""Comparison plots for notebooks 03_method_comparison and 04_mask_specific_vs_best.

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
from .tables import (BETTER, GROUPS, METRIC_GROUPS, metric_by_group, metric_errors, model_family, overall_table,
                     normalised_group_errors, score_by_group, winners_by_group, winners_by_metric)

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
# One colour per kind of metric (Accuracy, Structure, Uncertainty).
METRIC_GROUP_COLOURS = dict(zip(METRIC_GROUPS, MODEL_COLOURS[:3]))
CHANGE_LIMIT = 100.0   # % change shown in full; larger bars are cut at the edge (their label gives the value)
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


def plot_winners(scores: pd.DataFrame, dataset: str) -> Figure:
    """Only the winners: for each mask kind, the method with the lowest mean rank over the
    9 metrics (every metric weighted equally), with its raw server values."""

    table = winners_by_group(scores, dataset)
    colours = model_colours(list(dict.fromkeys(table["winner"])))
    columns = [*OFFICIAL_METRICS, "mean rank"]

    fig, ax = plt.subplots(figsize=(13, 1.3 + 0.45 * len(table)), constrained_layout=True)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(len(table) - 0.5, -0.5)
    for row, (group, winner) in enumerate(zip(table.index, table["winner"])):
        ax.add_patch(plt.Rectangle((-0.5, row - 0.4), len(columns), 0.8, color=colours[winner], alpha=0.15, linewidth=0))
        for col, column in enumerate(columns):
            value = float(table.loc[group, column])
            text = f"{value:.1f}" if column == "mean rank" else f"{value:.4g}"
            ax.text(col, row, text, ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(columns)), [f"{c}\n({BETTER[c]})" if c in BETTER else f"{c}\n(of {scores['model'].nunique()} methods)"
                                        for c in columns], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)), [f"{group}:  {winner}" for group, winner in zip(table.index, table["winner"])],
                  fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{dataset}: the winner of each mask kind (lowest mean rank over the 9 metrics, all weighted "
                 "equally) and its server values", fontsize=10, color=TEXT, loc="left")
    return fig


def plot_winners_by_metric(scores: pd.DataFrame, dataset: str) -> Figure:
    """One different winner for each metric (tables.winners_by_metric) on every mask kind, one
    panel per metric (raw server values), to see where the winners overlap and where they differ. In each
    panel the method that won that metric is drawn bold; the others are faded. The last point is
    the server's overall value (the mean over the mask kinds). Error-like metrics are on a log
    scale, so all mask kinds fit."""

    winners = winners_by_metric(scores, dataset)
    models = list(dict.fromkeys(winners))
    # Up to 9 lines: the 8 model colours plus a dark grey.
    colours = dict(zip(models, [*MODEL_COLOURS, "#4d4d4d"]))
    rows = scores[(scores["dataset"] == dataset) & (scores["group"] != "overall")]
    groups = [g for g in GROUPS if g in set(rows["group"])]
    x = np.arange(len(groups))
    overall = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")].set_index("model")

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    for ax, metric in zip(axes.flat, OFFICIAL_METRICS):
        values = rows.pivot(index="group", columns="model", values=metric).reindex(index=groups)
        for model in models:
            won = model == winners[metric]
            ax.plot(x, values[model], color=colours[model], linewidth=2.5 if won else 1.2,
                    alpha=1.0 if won else 0.45, marker="o", markersize=6 if won else 4,
                    zorder=3 if won else 2, label=model)
            ax.scatter([len(groups)], [overall.loc[model, metric]], marker="D", color=colours[model],
                       s=110 if won else 50, alpha=1.0 if won else 0.45,
                       edgecolor=TEXT if won else "white", linewidth=1.5 if won else 1, zorder=4 if won else 2)
        ax.axvline(len(groups) - 0.5, color=GRID, linewidth=1)   # sets the mean apart
        if metric in ["nrmse", "nmae", "crps", "calib_error"]:
            ax.set_yscale("log")
        if metric == "coverage_90":
            ax.axhline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.set_xticks([*x, len(groups)], [*(g.replace("_", "\n") for g in groups), "mean\n(overall)"], fontsize=8)
        ax.set_title(f"{metric} ({BETTER[metric]})\nwinner: {winners[metric]}", fontsize=9, color=TEXT, loc="left")
        _tidy(ax, "y")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for handle in handles:
        handle.set_alpha(1.0)
        handle.set_linewidth(2)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(models), 3), frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: the winner of each metric on every mask kind (server values; bold = that "
                 "panel's winner, diamond = mean over mask kinds)", fontsize=12, color=TEXT)
    return fig


def _winner_lines(ax: plt.Axes, values: pd.DataFrame, overall: pd.Series, colours: dict[str, str],
                  bold: str | None) -> None:
    """One line per model across the mask kinds, plus a diamond for its overall value; the
    `bold` model stands out and the others are faded (all full strength if bold is None)."""

    x = np.arange(len(values))
    for model, colour in colours.items():
        strong = bold is None or model == bold
        ax.plot(x, values[model], color=colour, linewidth=2.5 if model == bold else 1.2 if bold else 1.6,
                alpha=1.0 if strong else 0.45, marker="o", markersize=6 if model == bold else 4,
                zorder=3 if model == bold else 2, label=model)
        ax.scatter([len(x)], [overall[model]], marker="D", color=colour, s=110 if model == bold else 50,
                   alpha=1.0 if strong else 0.45, edgecolor=TEXT if model == bold else "white",
                   linewidth=1.5 if model == bold else 1, zorder=4 if model == bold else 2)
    ax.axvline(len(x) - 0.5, color=GRID, linewidth=1)   # sets the mean apart
    ax.set_xticks([*x, len(x)], [*(g.replace("_", "\n") for g in values.index), "mean\n(overall)"], fontsize=8)
    _tidy(ax, "y")


def _metric_grid(scores: pd.DataFrame, dataset: str, models: list[str], bold: dict[str, str | None],
                 labels: list[str], title: str) -> Figure:
    """The grid behind plot_winners_by_metric_group: one row per kind of metric
    (Accuracy, Structure, Uncertainty), one panel per metric with each model's server value on every
    mask kind (``bold[metric]`` stands out), then the row's mean normalised error
    (tables.normalised_group_errors: 0 = best of all methods, 1 = worst)."""

    colours = dict(zip(models, [*MODEL_COLOURS, "#4d4d4d"]))   # up to 9 lines: 8 colours plus a dark grey
    rows = scores[(scores["dataset"] == dataset) & (scores["group"] != "overall")]
    groups = [g for g in GROUPS if g in set(rows["group"])]
    overall = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")].set_index("model")
    normalised = normalised_group_errors(scores, dataset)
    normalised_overall = normalised[normalised["group"] == "overall"].set_index("model")
    normalised = normalised[normalised["group"] != "overall"]

    ncols = max(len(metrics) for metrics in METRIC_GROUPS.values()) + 1
    fig, axes = plt.subplots(len(METRIC_GROUPS), ncols, figsize=(4.4 * ncols, 4.2 * len(METRIC_GROUPS)),
                             constrained_layout=True)
    for row, (name, metrics) in enumerate(METRIC_GROUPS.items()):
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            values = rows.pivot(index="group", columns="model", values=metric).reindex(index=groups)
            _winner_lines(ax, values, overall[metric], colours, bold=bold[metric])
            if metric in ["nrmse", "nmae", "crps", "calib_error"]:
                ax.set_yscale("log")
            if metric == "coverage_90":
                ax.axhline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            best = labels[models.index(bold[metric])] if bold[metric] else "-"
            ax.set_title(f"{name}: {metric} ({BETTER[metric]})\nbest: {best}", fontsize=9, color=TEXT, loc="left")
        ax = axes[row, -1]   # the averages line up in the last column
        values = normalised.pivot(index="group", columns="model", values=name).reindex(index=groups)
        _winner_lines(ax, values, normalised_overall[name], colours, bold=None)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{name}: average of its metrics\nnormalised error (0 = best method, 1 = worst)",
                     fontsize=9, color=TEXT, loc="left", fontweight="bold")
        for ax in axes[row, len(metrics):-1]:
            ax.set_visible(False)

    handles, _ = axes[0, 0].get_legend_handles_labels()
    for handle in handles:
        handle.set_alpha(1.0)
        handle.set_linewidth(2)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=12, color=TEXT)
    return fig


def plot_winners_by_metric_group(scores: pd.DataFrame, dataset: str, models: list[str] | None = None) -> Figure:
    """The 9 metric winners (tables.winners_by_metric), one row per kind of metric (Accuracy,
    Structure, Uncertainty): each metric's raw server values, then the row's mean normalised
    error (tables.normalised_group_errors: 0 = best of all methods, 1 = worst).

    ``models`` draws these lines instead of the winners (at most 9; the 9th is dark grey);
    a panel whose winner is not among them has no bold line.
    """

    winners = winners_by_metric(scores, dataset)
    models = models or list(dict.fromkeys(winners))
    bold = {metric: winner if winner in models else None for metric, winner in winners.items()}
    return _metric_grid(scores, dataset, models, bold, models,
                        f"{dataset}: the 9 metric winners by kind of metric (server values; bold = that panel's "
                        "winner, diamond = mean over mask kinds; last panel of each row = the row's normalised average)")


def plot_group_averages(scores: pd.DataFrame, dataset: str, models: list[str] | None = None) -> Figure:
    """The 9 metric winners side by side on the three averages (Accuracy, Structure, Uncertainty):
    each the mean normalised error of its metrics (tables.normalised_group_errors: 0 = best of all
    methods, 1 = worst), per mask kind, with the mean over mask kinds as a diamond.

    ``models`` draws these lines instead of the winners (at most 9; the 9th is dark grey).
    """

    models = models or list(dict.fromkeys(winners_by_metric(scores, dataset)))
    colours = dict(zip(models, [*MODEL_COLOURS, "#4d4d4d"]))   # up to 9: 8 colours plus a dark grey
    groups = [g for g in GROUPS if g != "overall"]
    normalised = normalised_group_errors(scores, dataset)
    normalised_overall = normalised[normalised["group"] == "overall"].set_index("model")
    normalised = normalised[normalised["group"] != "overall"]

    fig, axes = plt.subplots(1, len(METRIC_GROUPS), figsize=(6 * len(METRIC_GROUPS), 5), sharey=True,
                             constrained_layout=True)
    for ax, (name, metrics) in zip(axes, METRIC_GROUPS.items()):
        values = normalised.pivot(index="group", columns="model", values=name)
        values = values.reindex(index=[g for g in groups if g in values.index])
        _winner_lines(ax, values, normalised_overall[name], colours, bold=None)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{name}\n(average of {', '.join(metrics)})", fontsize=11, color=TEXT, loc="left",
                     fontweight="bold")
    axes[0].set_ylabel("normalised error (0 = best method, 1 = worst)", fontsize=9, color=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: the 9 metric winners on each kind of metric (lower is better; "
                 "diamond = mean over mask kinds)", fontsize=12, color=TEXT)
    return fig


def change_in_error(scores: pd.DataFrame, dataset: str, model: str, reference: str, group: str) -> pd.Series:
    """% change in each metric's error, ``model`` vs ``reference`` on one group (negative = better).

    Each metric is first turned into an error (tables.metric_errors: 0 = perfect;
    coverage_90 as its distance from 0.90), so the sign means the same for all 9.
    """

    rows = scores[(scores["dataset"] == dataset) & (scores["group"] == group)]
    errors = metric_errors(rows).set_index("model")[OFFICIAL_METRICS]
    return 100 * (errors.loc[model] / errors.loc[reference] - 1)


def plot_change_in_error(scores: pd.DataFrame, dataset: str, model: str | list[str], reference: str,
                         groups: list[str] | None = None, title: str | None = None) -> Figure:
    """How much less (left) or more (right) error ``model`` has than ``reference``, per metric.

    One bar per metric, coloured by kind of metric (Accuracy, Structure,
    Uncertainty); the grey band marks +-1 % (unchanged). One panel per group
    in ``groups`` (default: just "overall"), or, if ``model`` is a list, one
    panel per model (on the first group). All panels share one scale. Bars
    beyond +-CHANGE_LIMIT % are cut at the edge; their label gives the value.
    """

    groups = groups or ["overall"]
    if isinstance(model, list):
        panels = [(name, groups[0], name) for name in model]
    else:
        panels = [(model, group, group.replace("_", " ")) for group in groups]
    metrics = [metric for group_metrics in METRIC_GROUPS.values() for metric in group_metrics]
    colours = [METRIC_GROUP_COLOURS[name] for name, group_metrics in METRIC_GROUPS.items() for _ in group_metrics]
    changes = [change_in_error(scores, dataset, name, reference, group)[metrics] for name, group, _ in panels]
    largest = max(float(np.nanmax(np.abs(change.to_numpy(dtype=float)))) for change in changes)
    limit = min(largest, CHANGE_LIMIT) + 22   # room for the labels

    ncols = min(len(panels), 4)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols if ncols > 1 else 8, 3.6 * nrows + 0.6),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    y = np.arange(len(metrics))[::-1]
    for ax, (_, _, panel_title), change in zip(axes.flat, panels, changes):
        values = change.to_numpy(dtype=float)
        ax.axvspan(-1, 1, color="#eeeeee", zorder=0)
        ax.barh(y, np.clip(values, -CHANGE_LIMIT, CHANGE_LIMIT), color=colours, height=0.65)
        for yi, value in zip(y, values):
            if not np.isfinite(value):
                continue
            shown = float(np.clip(value, -CHANGE_LIMIT, CHANGE_LIMIT))
            ax.annotate(f"{value:+.1f} %", (shown, yi), xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if value >= 0 else "right", va="center", fontsize=7, color=TEXT)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_xlim(-limit, limit)
        if len(panels) > 1:   # one panel: the figure title is enough
            ax.set_title(panel_title, fontsize=10, color=TEXT)
        ax.set_xlabel("change in error (%)   \u2190 better | worse \u2192", fontsize=8, color=TEXT_SECONDARY)
        _tidy(ax, "x")
        ax.set_yticks(y, metrics)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in METRIC_GROUP_COLOURS.values()]
    fig.legend(handles, list(METRIC_GROUP_COLOURS), loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    default_title = f"{model} vs {reference}" if not isinstance(model, list) else f"each vs {reference}"
    fig.suptitle(title or default_title, fontsize=11, color=TEXT)
    return fig


def plot_head_to_head(scores: pd.DataFrame, dataset: str, models: list[str], labels: list[str] | None = None,
                      title: str | None = None) -> Figure:
    """A few models side by side on all 9 overall server values: one small panel per metric, one row per
    kind of metric (Accuracy, Structure, Uncertainty). Each model keeps its colour; the best bar in each
    panel is solid with a star and the others are faded (for coverage_90, best = closest to 0.90)."""

    labels = labels or models
    colours = dict(zip(labels, MODEL_COLOURS))
    rows = scores[(scores["dataset"] == dataset) & (scores["group"] == "overall")].set_index("model")
    errors = metric_errors(rows.reset_index()).set_index("model")
    y = np.arange(len(models))[::-1]   # first model at the top

    ncols = max(len(metrics) for metrics in METRIC_GROUPS.values())
    fig, axes = plt.subplots(len(METRIC_GROUPS), ncols, figsize=(3.3 * ncols, 1.1 + 2.6 * len(METRIC_GROUPS)),
                             constrained_layout=True)
    for row, (name, metrics) in enumerate(METRIC_GROUPS.items()):
        for col in range(ncols):
            ax = axes[row, col]
            if col >= len(metrics):
                ax.set_visible(False)
                continue
            metric = metrics[col]
            values = rows.loc[models, metric].astype(float)
            best = errors.loc[models, metric].astype(float).idxmin()
            for yi, model, label in zip(y, models, labels):
                is_best = model == best
                ax.barh(yi, values[model], height=0.7, color=colours[label], alpha=1.0 if is_best else 0.35,
                        edgecolor="white", linewidth=2)
                ax.annotate(f"{values[model]:.3g}" + ("  ★" if is_best else ""), (values[model], yi),
                            xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT,
                            fontweight="bold" if is_best else "normal")
            if metric == "coverage_90":
                ax.axvline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.set_yticks(y, [""] * len(y))
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.set_xlim(0, values.max() * 1.45)
            ax.set_title(f"{metric}\n({BETTER[metric]})", fontsize=9, color=TEXT, loc="left")
            _tidy(ax, "x")
            ax.grid(False)
        axes[row, 0].set_ylabel(name, fontsize=11, color=METRIC_GROUP_COLOURS[name], fontweight="bold")

    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[label]) for label in labels]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=10)
    fig.suptitle(title or f"{dataset}: " + " vs ".join(labels) + " (★ = best)", fontsize=12, color=TEXT)
    return fig


def plot_by_mask_kind(scores: pd.DataFrame, dataset: str, models: list[str], metrics: list[str],
                      labels: list[str] | None = None, title: str | None = None) -> Figure:
    """A few models' server values of a few metrics across the mask kinds: one panel per metric, one
    line per model, with the overall value (the mean over mask kinds) as a diamond on the right."""

    labels = labels or models
    colours = dict(zip(models, MODEL_COLOURS))
    rows = scores[scores["dataset"] == dataset]
    kinds = [g for g in GROUPS if g != "overall" and g in set(rows["group"])]
    x = np.arange(len(kinds))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), constrained_layout=True)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        values = rows.pivot(index="group", columns="model", values=metric)
        for model, label in zip(models, labels):
            ax.plot(x, values.loc[kinds, model], marker="o", color=colours[model], linewidth=2, label=label)
            ax.scatter(len(kinds) + 0.6, values.loc["overall", model], marker="D", s=60, color=colours[model])
        if metric == "coverage_90":
            ax.axhline(0.90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.annotate("target 0.90", (0, 0.90), xytext=(0, 3), textcoords="offset points", fontsize=8,
                        color=TEXT_SECONDARY)
        ax.axvline(len(kinds) - 0.2, color=GRID, linewidth=1)   # sets "overall" apart
        ax.set_xticks([*x, len(kinds) + 0.6], [*[k.replace("_", "\n") for k in kinds], "overall"])
        ax.set_title(f"{metric} ({BETTER[metric]})", fontsize=10, color=TEXT, loc="left")
        _tidy(ax, "y")
    handles, legend_labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=len(models), frameon=False, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12, color=TEXT)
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
