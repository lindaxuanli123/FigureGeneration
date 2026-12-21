"""High-level, consistent scientific & presentation plotting functions.

Every function accepts a pandas DataFrame, optionally plots onto an existing
Matplotlib `Axes` (for multi-panel figures), honors global and per-call color
mappings, and returns `(fig, ax)`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from .layout import FigureCanvas, style_axes
from .stats import add_significance_brackets, compute_summary
from .style import StylePreset, THEME_COLORS, get_preset, resolve_colors


def _ensure_axes(
    ax: Axes | None,
    preset: str | StylePreset | None,
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, Axes, StylePreset]:
    """Return `(fig, ax, resolved_preset)`, creating a styled canvas if `ax` is None."""
    p = get_preset(preset)
    if ax is None:
        canvas = FigureCanvas(1, 1, preset=p, figsize=figsize)
        return canvas.fig, canvas.ax(0), p
    return ax.figure, ax, p


def _unique_in_order(series: pd.Series, order: Sequence[Any] | None = None) -> list[Any]:
    """Preserve explicit ordering if supplied; otherwise preserve appearance order."""
    if order is not None:
        return list(order)
    return list(pd.unique(series.dropna()))


def _place_legend(
    ax: Axes,
    *,
    title: str | None = None,
    loc: str = "best",
    preset: StylePreset,
    ncol: int | None = None,
) -> None:
    """Place a clean frameless legend inside or outside the axes."""
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return
    if loc == "outside_right":
        ax.legend(
            handles,
            labels,
            title=title,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            fontsize=preset.legend_size,
            title_fontsize=preset.legend_size,
        )
    elif loc == "outside_top":
        n_cols = ncol or min(len(labels), 4)
        ax.legend(
            handles,
            labels,
            title=title,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=n_cols,
            frameon=False,
            fontsize=preset.legend_size,
            title_fontsize=preset.legend_size,
        )
    else:
        ax.legend(
            handles,
            labels,
            title=title,
            loc=loc,
            ncol=ncol or 1,
            frameon=False,
            fontsize=preset.legend_size,
            title_fontsize=preset.legend_size,
        )


def plot_bar(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str | None = None,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    estimator: str = "mean",
    errorbar: str | None = "sd",
    show_points: bool = True,
    show_values: bool = True,
    value_fmt: str = "{:.1f}",
    horizontal: bool = False,
    bar_width: float = 0.68,
    alpha: float = 0.90,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    comparisons: Sequence[Sequence[Any]] | None = None,
    stat_test: str = "welch",
    stat_label_style: str = "stars",
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xtick_rotation: float = 0,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a publication/slide-ready bar or grouped bar chart with error bars & replicate overlay."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    categories = _unique_in_order(df[x], order)
    rng = np.random.default_rng(42)

    if hue is None:
        colors = resolve_colors(categories, palette=palette, color_map=color_map)
        positions = np.arange(len(categories), dtype=float)
        centers, errs = [], []
        for cat in categories:
            vals = df.loc[df[x] == cat, y].astype(float)
            c, e = compute_summary(vals, estimator=estimator, errorbar=errorbar)
            centers.append(c)
            errs.append(e)

        bar_colors = [colors[cat] for cat in categories]
        err_kw = {
            "ecolor": THEME_COLORS["text"],
            "elinewidth": max(1.0, p.spine_width * 1.1),
            "capsize": 4.0 if p.category == "presentation" else 2.5,
            "capthick": max(1.0, p.spine_width * 1.0),
        }

        if horizontal:
            ax.barh(
                positions,
                centers,
                height=bar_width,
                xerr=errs if errorbar else None,
                color=bar_colors,
                alpha=alpha,
                edgecolor=THEME_COLORS["background"],
                linewidth=p.bar_edge_width,
                error_kw=err_kw,
                zorder=2,
            )
            ax.set_yticks(positions)
            ax.set_yticklabels([str(c) for c in categories])
            ax.invert_yaxis()
        else:
            ax.bar(
                positions,
                centers,
                width=bar_width,
                yerr=errs if errorbar else None,
                color=bar_colors,
                alpha=alpha,
                edgecolor=THEME_COLORS["background"],
                linewidth=p.bar_edge_width,
                error_kw=err_kw,
                zorder=2,
            )
            ax.set_xticks(positions)
            ax.set_xticklabels([str(c) for c in categories])

        # Overlay individual replicates when there are >1 measurements per category
        if show_points:
            dot_size = (p.marker_size * 0.85) ** 2
            for idx, cat in enumerate(categories):
                vals = df.loc[df[x] == cat, y].astype(float).to_numpy()
                if len(vals) <= 1:
                    continue
                jitter = rng.uniform(-bar_width * 0.20, bar_width * 0.20, size=len(vals))
                if horizontal:
                    ax.scatter(
                        vals,
                        idx + jitter,
                        s=dot_size,
                        color=THEME_COLORS["text"],
                        edgecolor=THEME_COLORS["background"],
                        linewidth=0.7,
                        alpha=0.72,
                        zorder=4,
                    )
                else:
                    ax.scatter(
                        idx + jitter,
                        vals,
                        s=dot_size,
                        color=THEME_COLORS["text"],
                        edgecolor=THEME_COLORS["background"],
                        linewidth=0.7,
                        alpha=0.72,
                        zorder=4,
                    )

        # Clean numeric value labels
        if show_values:
            max_val = max(
                [c + e for c, e in zip(centers, errs) if not np.isnan(c)] + [float(df[y].max())],
                default=1.0,
            )
            offset = max_val * 0.025
            for idx, (c, e, cat) in enumerate(zip(centers, errs, categories)):
                if np.isnan(c):
                    continue
                vals = df.loc[df[x] == cat, y].astype(float)
                top = max(c + e, float(vals.max()) if show_points and len(vals) > 1 else c + e)
                label_txt = value_fmt.format(c)
                if horizontal:
                    ax.text(
                        top + offset,
                        idx,
                        label_txt,
                        va="center",
                        ha="left",
                        fontsize=p.annotation_size,
                        fontweight="medium",
                        color=THEME_COLORS["text"],
                    )
                else:
                    ax.text(
                        idx,
                        top + offset,
                        label_txt,
                        va="bottom",
                        ha="center",
                        fontsize=p.annotation_size,
                        fontweight="medium",
                        color=THEME_COLORS["text"],
                    )
            # Headroom so labels never clip against the top border
            if horizontal and xlim is None:
                lo, hi = ax.get_xlim()
                ax.set_xlim(lo, hi * 1.14)
            elif not horizontal and ylim is None:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi * 1.14)

    else:
        hue_cats = _unique_in_order(df[hue], hue_order)
        colors = resolve_colors(hue_cats, palette=palette, color_map=color_map)
        n_hue = len(hue_cats)
        group_width = min(0.82, max(bar_width, 0.76))
        single_w = group_width / max(n_hue, 1)
        base_positions = np.arange(len(categories), dtype=float)
        err_kw = {
            "ecolor": THEME_COLORS["text"],
            "elinewidth": max(0.9, p.spine_width),
            "capsize": 3.2 if p.category == "presentation" else 2.0,
            "capthick": max(0.9, p.spine_width * 0.9),
        }

        all_tops: list[float] = []
        for h_idx, h_cat in enumerate(hue_cats):
            offsets = base_positions - group_width / 2.0 + (h_idx + 0.5) * single_w
            centers, errs = [], []
            for cat in categories:
                vals = df.loc[(df[x] == cat) & (df[hue] == h_cat), y].astype(float)
                c, e = compute_summary(vals, estimator=estimator, errorbar=errorbar)
                centers.append(c)
                errs.append(e)

            if horizontal:
                ax.barh(
                    offsets,
                    centers,
                    height=single_w * 0.92,
                    xerr=errs if errorbar else None,
                    color=colors[h_cat],
                    alpha=alpha,
                    edgecolor=THEME_COLORS["background"],
                    linewidth=p.bar_edge_width,
                    error_kw=err_kw,
                    label=str(h_cat),
                    zorder=2,
                )
            else:
                ax.bar(
                    offsets,
                    centers,
                    width=single_w * 0.92,
                    yerr=errs if errorbar else None,
                    color=colors[h_cat],
                    alpha=alpha,
                    edgecolor=THEME_COLORS["background"],
                    linewidth=p.bar_edge_width,
                    error_kw=err_kw,
                    label=str(h_cat),
                    zorder=2,
                )

            if show_points:
                dot_size = (p.marker_size * 0.72) ** 2
                for c_idx, cat in enumerate(categories):
                    vals = df.loc[(df[x] == cat) & (df[hue] == h_cat), y].astype(float).to_numpy()
                    if len(vals) <= 1:
                        continue
                    jitter = rng.uniform(-single_w * 0.22, single_w * 0.22, size=len(vals))
                    if horizontal:
                        ax.scatter(
                            vals,
                            offsets[c_idx] + jitter,
                            s=dot_size,
                            color=THEME_COLORS["text"],
                            edgecolor=THEME_COLORS["background"],
                            linewidth=0.6,
                            alpha=0.70,
                            zorder=4,
                        )
                    else:
                        ax.scatter(
                            offsets[c_idx] + jitter,
                            vals,
                            s=dot_size,
                            color=THEME_COLORS["text"],
                            edgecolor=THEME_COLORS["background"],
                            linewidth=0.6,
                            alpha=0.70,
                            zorder=4,
                        )

            if show_values:
                max_y = float(df[y].max()) if len(df) else 1.0
                pad = max_y * 0.025
                for c_idx, (c, e, cat) in enumerate(zip(centers, errs, categories)):
                    if np.isnan(c):
                        continue
                    vals = df.loc[(df[x] == cat) & (df[hue] == h_cat), y].astype(float)
                    top = max(c + e, float(vals.max()) if show_points and len(vals) > 1 else c + e)
                    all_tops.append(top)
                    if horizontal:
                        ax.text(
                            top + pad,
                            offsets[c_idx],
                            value_fmt.format(c),
                            va="center",
                            ha="left",
                            fontsize=p.annotation_size * 0.9,
                            color=THEME_COLORS["text"],
                        )
                    else:
                        ax.text(
                            offsets[c_idx],
                            top + pad,
                            value_fmt.format(c),
                            va="bottom",
                            ha="center",
                            fontsize=p.annotation_size * 0.9,
                            color=THEME_COLORS["text"],
                        )

        if horizontal:
            ax.set_yticks(base_positions)
            ax.set_yticklabels([str(c) for c in categories])
            ax.invert_yaxis()
            if show_values and xlim is None:
                lo, hi = ax.get_xlim()
                ax.set_xlim(lo, hi * 1.14)
        else:
            ax.set_xticks(base_positions)
            ax.set_xticklabels([str(c) for c in categories])
            if show_values and ylim is None:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi * 1.15)

        _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    # Significance brackets (for ungrouped vertical bar charts)
    if comparisons and hue is None and not horizontal:
        add_significance_brackets(
            ax,
            df,
            x=x,
            y=y,
            order=categories,
            comparisons=comparisons,
            test=stat_test,
            label_style=stat_label_style,
            preset=p,
        )

    default_x = y if horizontal else x
    default_y = x if horizontal else y
    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else default_x,
        ylabel=ylabel if ylabel is not None else default_y,
        xlim=xlim,
        ylim=ylim,
        grid_axis="x" if horizontal else "y",
        xtick_rotation=xtick_rotation,
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_pie(
    data: pd.DataFrame,
    *,
    labels: str,
    values: str,
    donut: bool = True,
    donut_width: float = 0.42,
    center_text: str | None = None,
    other_threshold: float | None = 0.02,
    min_pct_label: float = 5.5,
    startangle: float = 90.0,
    sort_values: bool = True,
    show_legend: bool = True,
    legend_title: str | None = None,
    value_unit: str = "",
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a clean, non-overlapping Pie or Donut chart (great for NGS read fate composition)."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    agg = (
        data.dropna(subset=[labels, values])
        .groupby(labels, sort=False, as_index=False)[values]
        .sum()
    )
    if sort_values:
        agg = agg.sort_values(values, ascending=False).reset_index(drop=True)

    total = float(agg[values].sum())
    if total <= 0:
        raise ValueError("Sum of values for plot_pie must be > 0.")

    # Optional automatic grouping of very small slices into "Other"
    if other_threshold is not None and other_threshold > 0:
        frac = agg[values] / total
        small = agg[frac < other_threshold]
        if len(small) > 1:
            large = agg[frac >= other_threshold].copy()
            other_row = pd.DataFrame({labels: ["Other"], values: [float(small[values].sum())]})
            agg = pd.concat([large, other_row], ignore_index=True)

    cat_labels = [str(v) for v in agg[labels].tolist()]
    cat_vals = agg[values].astype(float).to_numpy()
    colors_dict = resolve_colors(cat_labels, palette=palette, color_map=color_map)
    slice_colors = [colors_dict[lbl] for lbl in cat_labels]

    def _autopct(pct: float) -> str:
        return f"{pct:.1f}%" if pct >= min_pct_label else ""

    wedge_props: dict[str, Any] = {
        "edgecolor": THEME_COLORS["background"],
        "linewidth": 2.0 if p.category == "presentation" else 1.2,
    }
    if donut:
        wedge_props["width"] = donut_width

    pct_distance = (1.0 - donut_width / 2.0) if donut else 0.65
    wedges, _, autotexts = ax.pie(
        cat_vals,
        labels=None if show_legend else cat_labels,
        colors=slice_colors,
        autopct=_autopct,
        pctdistance=pct_distance,
        startangle=startangle,
        counterclock=False,
        wedgeprops=wedge_props,
        textprops={"fontsize": p.annotation_size, "fontweight": "bold"},
    )

    # Set adaptive high-contrast text color (white on dark slices, charcoal on bright slices)
    for wedge, txt in zip(wedges, autotexts):
        r, g, b, _ = mcolors.to_rgba(wedge.get_facecolor())
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        txt.set_color("#FFFFFF" if luminance < 0.58 else THEME_COLORS["text"])

    if donut and center_text:
        ax.text(
            0,
            0,
            center_text,
            ha="center",
            va="center",
            fontsize=p.label_size,
            fontweight="bold",
            color=THEME_COLORS["text"],
            linespacing=1.25,
        )

    ax.set_aspect("equal")

    if show_legend:
        already_pct = (value_unit.strip() == "%") and abs(total - 100.0) <= 1.5
        legend_entries = []
        for lbl, val in zip(cat_labels, cat_vals):
            pct = (val / total) * 100.0
            if already_pct:
                legend_entries.append(f"{lbl}  ({pct:.1f}%)")
            else:
                val_str = f"{val:,.1f}{value_unit}" if val % 1 else f"{int(val):,}{value_unit}"
                legend_entries.append(f"{lbl}  ({pct:.1f}% · {val_str})")
        ax.legend(
            wedges,
            legend_entries,
            title=legend_title,
            loc="center left",
            bbox_to_anchor=(0.96, 0.5),
            frameon=False,
            fontsize=p.legend_size,
            title_fontsize=p.legend_size,
            handlelength=1.2,
        )

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        grid_axis=None,
        despine=False,
        preset=p,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig, ax


def plot_box(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str | None = None,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    show_points: bool = True,
    show_mean: bool = False,
    horizontal: bool = False,
    box_width: float = 0.58,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    comparisons: Sequence[Sequence[Any]] | None = None,
    stat_test: str = "welch",
    stat_label_style: str = "stars",
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xtick_rotation: float = 0,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a styled box plot with optional replicate strip overlay, mean markers & stats."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    x_order = _unique_in_order(df[x], order)
    h_order = _unique_in_order(df[hue], hue_order) if hue else None
    color_keys = h_order if hue else x_order
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    plot_x, plot_y = (y, x) if horizontal else (x, y)
    box_kw: dict[str, Any] = {
        "data": df,
        "x": plot_x,
        "y": plot_y,
        "order": x_order,
        "width": box_width,
        "showfliers": not show_points,
        "showmeans": show_mean,
        "meanprops": {
            "marker": "D",
            "markerfacecolor": "#FFFFFF",
            "markeredgecolor": THEME_COLORS["text"],
            "markersize": p.marker_size * 0.8,
            "zorder": 5,
        },
        "medianprops": {"color": THEME_COLORS["text"], "linewidth": max(1.5, p.spine_width * 1.4)},
        "whiskerprops": {"color": THEME_COLORS["spine"], "linewidth": p.spine_width},
        "capprops": {"color": THEME_COLORS["spine"], "linewidth": p.spine_width},
        "boxprops": {"edgecolor": THEME_COLORS["text"], "linewidth": p.spine_width, "alpha": 0.80},
        "ax": ax,
    }

    if hue is not None:
        sns.boxplot(hue=hue, hue_order=h_order, palette=colors, **box_kw)
    else:
        sns.boxplot(hue=x, hue_order=x_order, palette=colors, legend=False, **box_kw)

    if show_points:
        strip_kw: dict[str, Any] = {
            "data": df,
            "x": plot_x,
            "y": plot_y,
            "order": x_order,
            "dodge": hue is not None,
            "jitter": 0.16,
            "size": p.marker_size * 0.72,
            "color": THEME_COLORS["text"],
            "edgecolor": THEME_COLORS["background"],
            "linewidth": 0.6,
            "alpha": 0.65,
            "legend": False,
            "ax": ax,
            "zorder": 4,
        }
        if hue is not None:
            sns.stripplot(hue=hue, hue_order=h_order, **strip_kw)
        else:
            sns.stripplot(**strip_kw)

    if hue is not None:
        _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    if comparisons and hue is None and not horizontal:
        add_significance_brackets(
            ax,
            df,
            x=x,
            y=y,
            order=x_order,
            comparisons=comparisons,
            test=stat_test,
            label_style=stat_label_style,
            preset=p,
        )

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else plot_x,
        ylabel=ylabel if ylabel is not None else plot_y,
        xlim=xlim,
        ylim=ylim,
        grid_axis="x" if horizontal else "y",
        xtick_rotation=xtick_rotation,
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_violin(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str | None = None,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    inner: str | None = "box",
    split: bool = False,
    show_points: bool = True,
    horizontal: bool = False,
    cut: float = 1.5,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    comparisons: Sequence[Sequence[Any]] | None = None,
    stat_test: str = "welch",
    stat_label_style: str = "stars",
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xtick_rotation: float = 0,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a styled violin plot with inner box/quartiles and optional replicate overlay."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    x_order = _unique_in_order(df[x], order)
    h_order = _unique_in_order(df[hue], hue_order) if hue else None
    color_keys = h_order if hue else x_order
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    plot_x, plot_y = (y, x) if horizontal else (x, y)
    v_kw: dict[str, Any] = {
        "data": df,
        "x": plot_x,
        "y": plot_y,
        "order": x_order,
        "inner": inner,
        "cut": cut,
        "linewidth": p.spine_width,
        "linecolor": THEME_COLORS["text"],
        "saturation": 0.9,
        "ax": ax,
    }

    if hue is not None:
        sns.violinplot(
            hue=hue,
            hue_order=h_order,
            palette=colors,
            split=split and len(h_order or []) == 2,
            **v_kw,
        )
    else:
        sns.violinplot(hue=x, hue_order=x_order, palette=colors, legend=False, **v_kw)

    # Slightly soften violin fills so inner summary & replicate dots pop cleanly
    for collection in ax.collections:
        collection.set_alpha(0.76)

    if show_points and not split:
        strip_kw: dict[str, Any] = {
            "data": df,
            "x": plot_x,
            "y": plot_y,
            "order": x_order,
            "dodge": hue is not None,
            "jitter": 0.12,
            "size": p.marker_size * 0.65,
            "color": THEME_COLORS["text"],
            "edgecolor": THEME_COLORS["background"],
            "linewidth": 0.5,
            "alpha": 0.55,
            "legend": False,
            "ax": ax,
            "zorder": 4,
        }
        if hue is not None:
            sns.stripplot(hue=hue, hue_order=h_order, **strip_kw)
        else:
            sns.stripplot(**strip_kw)

    if hue is not None:
        _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    if comparisons and hue is None and not horizontal:
        add_significance_brackets(
            ax,
            df,
            x=x,
            y=y,
            order=x_order,
            comparisons=comparisons,
            test=stat_test,
            label_style=stat_label_style,
            preset=p,
        )

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else plot_x,
        ylabel=ylabel if ylabel is not None else plot_y,
        xlim=xlim,
        ylim=ylim,
        grid_axis="x" if horizontal else "y",
        xtick_rotation=xtick_rotation,
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_heatmap(
    data: pd.DataFrame,
    *,
    index: str | None = None,
    columns: str | None = None,
    values: str | None = None,
    aggfunc: str = "mean",
    row_order: Sequence[Any] | None = None,
    col_order: Sequence[Any] | None = None,
    cmap: str = "YlGnBu",
    annot: bool = True,
    fmt: str = ".1f",
    center: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    square: bool = False,
    cbar_label: str | None = None,
    linewidths: float = 1.2,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xtick_rotation: float = 0,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a crisp annotated heatmap from either a long-form table or a pre-pivoted matrix."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)

    if index is not None and columns is not None and values is not None:
        matrix = data.pivot_table(index=index, columns=columns, values=values, aggfunc=aggfunc)
        if row_order is not None:
            matrix = matrix.reindex(index=list(row_order))
        if col_order is not None:
            matrix = matrix.reindex(columns=list(col_order))
        default_x, default_y = columns, index
    else:
        matrix = data.copy()
        if index is not None and index in matrix.columns:
            matrix = matrix.set_index(index)
        default_x = str(matrix.columns.name or "")
        default_y = str(matrix.index.name or "")

    cbar_kws: dict[str, Any] = {"shrink": 0.88, "pad": 0.03}
    if cbar_label:
        cbar_kws["label"] = cbar_label

    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        annot=annot,
        fmt=fmt,
        center=center,
        vmin=vmin,
        vmax=vmax,
        square=square,
        linewidths=linewidths,
        linecolor=THEME_COLORS["background"],
        annot_kws={"fontsize": p.annotation_size, "fontweight": "medium"},
        cbar_kws=cbar_kws,
    )

    # Ensure colorbar text matches preset typography
    if ax.collections and ax.collections[0].colorbar is not None:
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=p.tick_size * 0.92, colors=THEME_COLORS["text"])
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=p.label_size * 0.95, color=THEME_COLORS["text"], labelpad=8)
        cbar.outline.set_visible(False)

    ax.tick_params(axis="both", length=0)
    for label in ax.get_yticklabels():
        label.set_rotation(0)

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else default_x,
        ylabel=ylabel if ylabel is not None else default_y,
        grid_axis=None,
        xtick_rotation=xtick_rotation,
        despine=False,
        preset=p,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig, ax


def plot_line(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str | None = None,
    hue_order: Sequence[Any] | None = None,
    estimator: str = "mean",
    errorbar: str | None = "sd",
    markers: bool = True,
    show_points: bool = False,
    band_alpha: float = 0.18,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    xtick_rotation: float = 0,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a line / titration / trace curve plot with optional shaded error bands."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    marker_cycle = ["o", "s", "^", "D", "v", "P", "X"]
    groups = _unique_in_order(df[hue], hue_order) if hue else [None]
    color_keys = groups if hue else [y]
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    for idx, grp in enumerate(groups):
        sub = df if grp is None else df[df[hue] == grp]
        x_vals = sorted(sub[x].unique())
        centers, errs = [], []
        for xv in x_vals:
            vals = sub.loc[sub[x] == xv, y].astype(float)
            c, e = compute_summary(vals, estimator=estimator, errorbar=errorbar)
            centers.append(c)
            errs.append(e)

        x_arr = np.asarray(x_vals)
        c_arr = np.asarray(centers, dtype=float)
        e_arr = np.asarray(errs, dtype=float)
        col = colors[y if grp is None else grp]
        marker = marker_cycle[idx % len(marker_cycle)] if markers else None

        ax.plot(
            x_arr,
            c_arr,
            color=col,
            linewidth=p.line_width,
            marker=marker,
            markersize=p.marker_size,
            markeredgecolor=THEME_COLORS["background"],
            markeredgewidth=0.9,
            label=str(grp) if grp is not None else None,
            zorder=3,
        )

        if errorbar and np.any(e_arr > 0):
            ax.fill_between(
                x_arr,
                c_arr - e_arr,
                c_arr + e_arr,
                color=col,
                alpha=band_alpha,
                linewidth=0,
                zorder=2,
            )

        if show_points:
            ax.scatter(
                sub[x],
                sub[y],
                s=(p.marker_size * 0.65) ** 2,
                color=col,
                edgecolor=THEME_COLORS["background"],
                linewidth=0.5,
                alpha=0.55,
                zorder=4,
            )

    if hue is not None:
        _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else x,
        ylabel=ylabel if ylabel is not None else y,
        xlim=xlim,
        ylim=ylim,
        xscale=xscale,
        yscale=yscale,
        grid_axis="both",
        xtick_rotation=xtick_rotation,
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_scatter(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str | None = None,
    hue_order: Sequence[Any] | None = None,
    size: str | None = None,
    label_col: str | None = None,
    trendline: bool = False,
    target_zone: Mapping[str, Any] | None = None,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a scatter / Pareto trade-off plot with optional target zone, labels, and trendline.

    `target_zone` example:
        {"xmin": 20, "xmax": 45, "ymin": 0, "ymax": 12, "label": "Optimal QC Zone"}
    """
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    # Optional optimal region shading (drawn behind points)
    if target_zone:
        x_lo = float(target_zone.get("xmin", df[x].min()))
        x_hi = float(target_zone.get("xmax", df[x].max()))
        y_lo = float(target_zone.get("ymin", df[y].min()))
        y_hi = float(target_zone.get("ymax", df[y].max()))
        zone_color = target_zone.get("color", THEME_COLORS["target_zone"])
        rect = mpatches.Rectangle(
            (x_lo, y_lo),
            x_hi - x_lo,
            y_hi - y_lo,
            facecolor=zone_color,
            edgecolor=zone_color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.12,
            zorder=1,
        )
        ax.add_patch(rect)
        # Draw subtle dashed border separately so border stays legible
        border = mpatches.Rectangle(
            (x_lo, y_lo),
            x_hi - x_lo,
            y_hi - y_lo,
            facecolor="none",
            edgecolor=zone_color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.65,
            zorder=1,
        )
        ax.add_patch(border)
        if target_zone.get("label"):
            ax.text(
                x_hi - (x_hi - x_lo) * 0.04,
                y_hi - (y_hi - y_lo) * 0.06,
                str(target_zone["label"]),
                ha="right",
                va="top",
                fontsize=p.annotation_size,
                fontweight="bold",
                color=zone_color,
                zorder=2,
            )

    groups = _unique_in_order(df[hue], hue_order) if hue else [None]
    color_keys = groups if hue else [y]
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    # Normalize bubble sizes if `size` column provided
    base_s = (p.marker_size * 1.25) ** 2
    if size is not None:
        s_vals = df[size].astype(float)
        s_min, s_max = float(s_vals.min()), float(s_vals.max())
        if s_max > s_min:
            norm_s = 0.6 + 2.2 * (s_vals - s_min) / (s_max - s_min)
        else:
            norm_s = pd.Series(1.0, index=df.index)
        sizes_series = base_s * norm_s
    else:
        sizes_series = pd.Series(base_s, index=df.index)

    for grp in groups:
        sub = df if grp is None else df[df[hue] == grp]
        col = colors[y if grp is None else grp]
        ax.scatter(
            sub[x],
            sub[y],
            s=sizes_series.loc[sub.index],
            color=col,
            edgecolor=THEME_COLORS["background"],
            linewidth=0.9,
            alpha=0.88,
            label=str(grp) if grp is not None else None,
            zorder=3,
        )

    if trendline and len(df) >= 3:
        xv = df[x].astype(float).to_numpy()
        yv = df[y].astype(float).to_numpy()
        res = scipy_stats.linregress(xv, yv)
        x_grid = np.linspace(xv.min(), xv.max(), 100)
        ax.plot(
            x_grid,
            res.intercept + res.slope * x_grid,
            color=THEME_COLORS["spine"],
            linestyle="--",
            linewidth=max(1.2, p.line_width * 0.7),
            zorder=2,
        )
        ax.text(
            0.03,
            0.95,
            f"R² = {res.rvalue ** 2:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=p.annotation_size,
            fontweight="medium",
            color=THEME_COLORS["text"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": THEME_COLORS["background"],
                "edgecolor": THEME_COLORS["grid"],
                "alpha": 0.9,
            },
            zorder=5,
        )

    if label_col is not None and label_col in df.columns:
        # Sort by x so nearby point labels alternate vertical offsets to avoid overlap
        labeled = df.sort_values([x, y]).reset_index(drop=True)
        x_span = max(float(labeled[x].max() - labeled[x].min()), 1e-6)
        y_span = max(float(labeled[y].max() - labeled[y].min()), 1e-6)
        placed: list[tuple[float, float]] = []
        for _, row in labeled.iterrows():
            px, py = float(row[x]), float(row[y])
            dx, dy = 6, 5
            for ox, oy in placed:
                if abs(px - ox) / x_span < 0.09 and abs(py - oy) / y_span < 0.09:
                    dy = -12 if dy > 0 else 8
            placed.append((px, py))
            ax.annotate(
                str(row[label_col]),
                (px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=p.annotation_size * 0.92,
                color=THEME_COLORS["text"],
                zorder=5,
            )

    if hue is not None:
        if size is not None:
            # Uniform-size proxy handles so bubble size doesn't distort legend markers
            proxy_handles = [
                mlines.Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markersize=p.marker_size * 1.1,
                    markerfacecolor=colors[grp],
                    markeredgecolor=THEME_COLORS["background"],
                    markeredgewidth=0.8,
                    label=str(grp),
                )
                for grp in groups
            ]
            ax.legend(
                handles=proxy_handles,
                title=legend_title if legend_title is not None else hue,
                loc=legend_loc,
                frameon=False,
                fontsize=p.legend_size,
                title_fontsize=p.legend_size,
            )
        else:
            _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else x,
        ylabel=ylabel if ylabel is not None else y,
        xlim=xlim,
        ylim=ylim,
        xscale=xscale,
        yscale=yscale,
        grid_axis="both",
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_stacked_bar(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    aggfunc: str = "sum",
    normalize: bool = True,
    horizontal: bool = False,
    bar_width: float = 0.62,
    show_values: bool = True,
    value_fmt: str | None = None,
    min_segment_label: float = 5.5,
    alpha: float = 0.92,
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "outside_right",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xtick_rotation: float = 0,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a 100% normalized or raw stacked bar chart (ideal for multi-protocol NGS read composition)."""
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y, hue]).copy()

    x_cats = _unique_in_order(df[x], order)
    h_cats = _unique_in_order(df[hue], hue_order)
    colors = resolve_colors(h_cats, palette=palette, color_map=color_map)

    pivot = (
        df.pivot_table(index=x, columns=hue, values=y, aggfunc=aggfunc, fill_value=0.0)
        .reindex(index=x_cats, columns=h_cats, fill_value=0.0)
    )

    if normalize:
        row_totals = pivot.sum(axis=1).replace(0, np.nan)
        pivot = pivot.div(row_totals, axis=0).fillna(0.0) * 100.0

    fmt = value_fmt if value_fmt is not None else ("{:.1f}%" if normalize else "{:.1f}")
    positions = np.arange(len(x_cats), dtype=float)
    cumulative = np.zeros(len(x_cats), dtype=float)

    for h_cat in h_cats:
        vals = pivot[h_cat].to_numpy(dtype=float)
        col = colors[h_cat]
        r, g, b, _ = mcolors.to_rgba(col)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        txt_color = "#FFFFFF" if luminance < 0.58 else THEME_COLORS["text"]

        if horizontal:
            ax.barh(
                positions,
                vals,
                left=cumulative,
                height=bar_width,
                color=col,
                alpha=alpha,
                edgecolor=THEME_COLORS["background"],
                linewidth=p.bar_edge_width,
                label=str(h_cat),
                zorder=2,
            )
        else:
            ax.bar(
                positions,
                vals,
                bottom=cumulative,
                width=bar_width,
                color=col,
                alpha=alpha,
                edgecolor=THEME_COLORS["background"],
                linewidth=p.bar_edge_width,
                label=str(h_cat),
                zorder=2,
            )

        if show_values:
            for idx, (val, start) in enumerate(zip(vals, cumulative)):
                if val < min_segment_label:
                    continue
                mid = start + val / 2.0
                if horizontal:
                    ax.text(
                        mid,
                        idx,
                        fmt.format(val),
                        ha="center",
                        va="center",
                        fontsize=p.annotation_size * 0.92,
                        fontweight="bold",
                        color=txt_color,
                        zorder=4,
                    )
                else:
                    ax.text(
                        idx,
                        mid,
                        fmt.format(val),
                        ha="center",
                        va="center",
                        fontsize=p.annotation_size * 0.92,
                        fontweight="bold",
                        color=txt_color,
                        zorder=4,
                    )

        cumulative = cumulative + vals

    if horizontal:
        ax.set_yticks(positions)
        ax.set_yticklabels([str(c) for c in x_cats])
        ax.invert_yaxis()
        if normalize and xlim is None:
            xlim = (0, 100)
    else:
        ax.set_xticks(positions)
        ax.set_xticklabels([str(c) for c in x_cats])
        if normalize and ylim is None:
            ylim = (0, 100)

    _place_legend(
        ax,
        title=legend_title if legend_title is not None else hue,
        loc=legend_loc,
        preset=p,
    )

    default_x = ("Composition (%)" if normalize else y) if horizontal else x
    default_y = x if horizontal else ("Composition (%)" if normalize else y)
    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else default_x,
        ylabel=ylabel if ylabel is not None else default_y,
        xlim=xlim,
        ylim=ylim,
        grid_axis="x" if horizontal else "y",
        xtick_rotation=xtick_rotation,
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def _parse_region(
    region: Mapping[str, Any] | Sequence[float] | None,
    default_label: str,
    default_color: str,
) -> dict[str, Any] | None:
    """Normalize a `(xmin, xmax)` tuple/list or dict into a region config dict."""
    if region is None:
        return None
    if isinstance(region, Mapping):
        return {
            "xmin": float(region["xmin"]),
            "xmax": float(region["xmax"]),
            "label": region.get("label", default_label),
            "color": region.get("color", default_color),
        }
    if len(region) == 2:
        return {
            "xmin": float(region[0]),
            "xmax": float(region[1]),
            "label": default_label,
            "color": default_color,
        }
    raise ValueError(f"Region must be a (xmin, xmax) pair or dict, got {region!r}.")


def plot_fragment_trace(
    data: pd.DataFrame,
    *,
    x: str = "fragment_size_bp",
    y: str = "signal_fu",
    hue: str | None = None,
    hue_order: Sequence[Any] | None = None,
    normalize: str | None = None,
    fill: bool = True,
    fill_alpha: float = 0.14,
    dimer_region: Mapping[str, Any] | Sequence[float] | None = None,
    target_region: Mapping[str, Any] | Sequence[float] | None = None,
    annotate_peaks: bool = True,
    peak_unit: str = "bp",
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "upper right",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xscale: str | None = None,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a Bioanalyzer / TapeStation-style NGS fragment-size trace plot.

    Supports optional shaded adapter-dimer and target-library windows, peak normalization
    (`normalize="max"` or `"area"`), and automatic library peak annotations.
    """
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    dimer_cfg = _parse_region(dimer_region, "Adapter Dimer", "#D55E00")
    target_cfg = _parse_region(target_region, "Target Library", "#009E73")

    groups = _unique_in_order(df[hue], hue_order) if hue else [None]
    color_keys = groups if hue else [y]
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    peaks: list[tuple[float, float, str, str]] = []
    max_y_overall = 0.0

    for grp in groups:
        sub = (df if grp is None else df[df[hue] == grp]).sort_values(x)
        # Average if multiple replicates exist at identical fragment lengths
        grouped = sub.groupby(x, as_index=False)[y].mean().sort_values(x)
        xv = grouped[x].astype(float).to_numpy()
        yv = grouped[y].astype(float).to_numpy()

        if normalize == "max":
            peak_val = float(np.max(yv)) if len(yv) else 1.0
            if peak_val > 0:
                yv = yv / peak_val
        elif normalize == "area":
            area = float(np.trapezoid(yv, xv)) if hasattr(np, "trapezoid") else float(np.trapz(yv, xv))
            if area > 0:
                yv = (yv / area) * 100.0
        elif normalize not in (None, "none"):
            raise ValueError(f"Unsupported normalize='{normalize}'. Use None, 'max', or 'area'.")

        if len(yv):
            max_y_overall = max(max_y_overall, float(np.max(yv)))

        col = colors[y if grp is None else grp]
        ax.plot(
            xv,
            yv,
            color=col,
            linewidth=p.line_width,
            label=str(grp) if grp is not None else None,
            zorder=3,
        )
        if fill:
            ax.fill_between(xv, 0, yv, color=col, alpha=fill_alpha, linewidth=0, zorder=2)

        if annotate_peaks and len(xv) > 0:
            # Find primary library peak outside adapter dimer zone when dimer_region is set
            mask = np.ones(len(xv), dtype=bool)
            if dimer_cfg is not None:
                outside = (xv < dimer_cfg["xmin"]) | (xv > dimer_cfg["xmax"])
                if np.any(outside):
                    mask = outside
            cand_x, cand_y = xv[mask], yv[mask]
            idx_max = int(np.argmax(cand_y))
            peaks.append((float(cand_x[idx_max]), float(cand_y[idx_max]), str(grp or ""), col))

    # Reserve comfortable headroom above peaks for annotations & region badges
    if ylim is None and max_y_overall > 0:
        ax.set_ylim(0, max_y_overall * 1.24)
    elif ylim is not None:
        ax.set_ylim(ylim)

    # Shaded regions (adapter dimer warning & target library window)
    for reg, alpha_val in ((dimer_cfg, 0.11), (target_cfg, 0.09)):
        if reg is None:
            continue
        ax.axvspan(
            reg["xmin"],
            reg["xmax"],
            color=reg["color"],
            alpha=alpha_val,
            linewidth=0,
            zorder=1,
        )
        ax.axvline(reg["xmin"], color=reg["color"], linestyle=":", linewidth=0.9, alpha=0.55, zorder=1)
        ax.axvline(reg["xmax"], color=reg["color"], linestyle=":", linewidth=0.9, alpha=0.55, zorder=1)
        if reg.get("label"):
            x_mid = 0.5 * (reg["xmin"] + reg["xmax"])
            ax.text(
                x_mid,
                0.97,
                str(reg["label"]),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=p.annotation_size * 0.92,
                fontweight="bold",
                color=reg["color"],
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": THEME_COLORS["background"],
                    "edgecolor": "none",
                    "alpha": 0.78,
                },
                zorder=5,
            )

    # Annotate primary peaks with subtle collision-avoidance staggering
    if annotate_peaks and peaks:
        peaks.sort(key=lambda item: item[0])
        x_lo, x_hi = ax.get_xlim()
        x_span = max(x_hi - x_lo, 1.0)
        placed_peaks: list[tuple[float, float]] = []
        y_lo, y_hi = ax.get_ylim()
        y_span = max(y_hi - y_lo, 1e-6)
        for px, py, _lbl, col in peaks:
            ax.scatter(
                [px],
                [py],
                s=(p.marker_size * 0.85) ** 2,
                color=col,
                edgecolor=THEME_COLORS["background"],
                linewidth=0.9,
                zorder=5,
            )
            dy_pts = 7
            dx_pts = 0
            for ox, oy in placed_peaks:
                if abs(px - ox) / x_span < 0.08 and abs(py - oy) / y_span < 0.12:
                    dy_pts += 12
                    dx_pts = 10 if px >= ox else -10
            placed_peaks.append((px, py))
            peak_text = f"{px:.0f} {peak_unit}".strip()
            ax.annotate(
                peak_text,
                (px, py),
                xytext=(dx_pts, dy_pts),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=p.annotation_size * 0.92,
                fontweight="bold",
                color=col,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": THEME_COLORS["background"],
                    "edgecolor": "none",
                    "alpha": 0.78,
                },
                zorder=6,
            )

    if hue is not None:
        _place_legend(ax, title=legend_title if legend_title is not None else hue, loc=legend_loc, preset=p)

    default_y = (
        "Normalized Signal (Peak = 1.0)"
        if normalize == "max"
        else ("Relative Density (%)" if normalize == "area" else y)
    )
    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else "Fragment Size (bp)",
        ylabel=ylabel if ylabel is not None else default_y,
        xlim=xlim,
        ylim=ax.get_ylim() if ylim is None else ylim,
        xscale=xscale,
        grid_axis="both",
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax


def plot_gc_bias(
    data: pd.DataFrame,
    *,
    x: str = "gc_pct",
    y: str = "norm_coverage",
    hue: str | None = None,
    hue_order: Sequence[Any] | None = None,
    gc_hist_col: str | None = None,
    gc_hist_label: str = "Genome Windows (%)",
    estimator: str = "mean",
    errorbar: str | None = "sd",
    markers: bool = True,
    band_alpha: float = 0.16,
    ideal_line: float | None = 1.0,
    ideal_band: Sequence[float] | None = (0.8, 1.2),
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_title: str | None = None,
    legend_loc: str = "lower center",
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Create a Picard/MultiQC-style NGS GC content coverage bias plot.

    Shows normalized coverage vs. GC % with optional SD/SEM/CI95 ribbons, an ideal 1.0x
    uniform coverage line, a ±20% uniformity band, and an optional background genome GC histogram.
    """
    fig, ax, p = _ensure_axes(ax, preset, figsize)
    df = data.dropna(subset=[x, y]).copy()

    # Optional background GC distribution histogram on a secondary right axis
    if gc_hist_col is not None and gc_hist_col in df.columns:
        hist_df = df.groupby(x, as_index=False)[gc_hist_col].mean().sort_values(x)
        hx = hist_df[x].astype(float).to_numpy()
        hy = hist_df[gc_hist_col].astype(float).to_numpy()
        bar_w = float(np.median(np.diff(hx))) * 0.78 if len(hx) > 1 else 3.0

        ax2 = ax.twinx()
        ax2.bar(
            hx,
            hy,
            width=bar_w,
            color="#CBD5E1",
            edgecolor="none",
            alpha=0.45,
            zorder=0,
        )
        ax2.set_ylim(0, max(float(np.max(hy)) * 2.2, 1.0))
        ax2.set_ylabel(
            gc_hist_label,
            fontsize=p.label_size * 0.9,
            color=THEME_COLORS["muted"],
            labelpad=8,
        )
        ax2.tick_params(axis="y", labelsize=p.tick_size * 0.9, colors=THEME_COLORS["muted"])
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_visible(False)
        ax2.spines["right"].set_color("#CBD5E1")
        ax2.spines["right"].set_linewidth(p.spine_width * 0.85)
        ax2.grid(False)

        # Keep primary coverage curves cleanly in front of background histogram
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

    # Ideal uniformity tolerance band (e.g. 0.8x – 1.2x)
    if ideal_band is not None and len(ideal_band) == 2:
        b_lo, b_hi = float(ideal_band[0]), float(ideal_band[1])
        ax.axhspan(b_lo, b_hi, color=THEME_COLORS["target_zone"], alpha=0.09, linewidth=0, zorder=1)
        ax.text(
            0.99,
            b_hi,
            f" Uniformity Band ({b_lo:.1f}–{b_hi:.1f}×) ",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=p.annotation_size * 0.88,
            color="#047857",
            alpha=0.9,
            zorder=4,
        )

    # Ideal 1.0x reference line
    if ideal_line is not None:
        ax.axhline(
            float(ideal_line),
            color=THEME_COLORS["spine"],
            linestyle="--",
            linewidth=max(1.1, p.spine_width * 1.15),
            alpha=0.85,
            zorder=2,
        )

    # Coverage curves per protocol / condition
    marker_cycle = ["o", "s", "^", "D", "v", "P"]
    groups = _unique_in_order(df[hue], hue_order) if hue else [None]
    color_keys = groups if hue else [y]
    colors = resolve_colors(color_keys, palette=palette, color_map=color_map)

    y_max_seen = 1.4
    for idx, grp in enumerate(groups):
        sub = df if grp is None else df[df[hue] == grp]
        x_vals = sorted(sub[x].unique())
        centers, errs = [], []
        for xv in x_vals:
            vals = sub.loc[sub[x] == xv, y].astype(float)
            c, e = compute_summary(vals, estimator=estimator, errorbar=errorbar)
            centers.append(c)
            errs.append(e)

        x_arr = np.asarray(x_vals, dtype=float)
        c_arr = np.asarray(centers, dtype=float)
        e_arr = np.asarray(errs, dtype=float)
        if len(c_arr):
            y_max_seen = max(y_max_seen, float(np.nanmax(c_arr + e_arr)))

        col = colors[y if grp is None else grp]
        marker = marker_cycle[idx % len(marker_cycle)] if markers else None

        ax.plot(
            x_arr,
            c_arr,
            color=col,
            linewidth=p.line_width,
            marker=marker,
            markersize=p.marker_size * 0.9,
            markeredgecolor=THEME_COLORS["background"],
            markeredgewidth=0.8,
            label=str(grp) if grp is not None else None,
            zorder=4,
        )
        if errorbar and np.any(e_arr > 0):
            ax.fill_between(
                x_arr,
                c_arr - e_arr,
                c_arr + e_arr,
                color=col,
                alpha=band_alpha,
                linewidth=0,
                zorder=3,
            )

    if hue is not None:
        _place_legend(
            ax,
            title=legend_title if legend_title is not None else hue,
            loc=legend_loc,
            preset=p,
            ncol=min(len(groups), 4) if "center" in legend_loc else None,
        )

    final_ylim = ylim if ylim is not None else (0.0, max(1.6, y_max_seen * 1.15))
    style_axes(
        ax,
        title=title,
        subtitle=subtitle,
        xlabel=xlabel if xlabel is not None else "GC Content (%)",
        ylabel=ylabel if ylabel is not None else "Normalized Coverage (Relative to Mean)",
        xlim=xlim,
        ylim=final_ylim,
        grid_axis="both",
        reference_lines=reference_lines,
        preset=p,
    )
    return fig, ax

