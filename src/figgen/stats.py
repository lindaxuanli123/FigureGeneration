"""Lightweight statistical aggregation and pairwise significance bracket annotations."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from scipy import stats as scipy_stats

from .style import StylePreset, THEME_COLORS, get_preset


def compute_summary(
    values: Sequence[float] | pd.Series,
    estimator: str = "mean",
    errorbar: str | None = "sd",
) -> tuple[float, float]:
    """Compute central tendency (mean/median) and symmetric error bar half-width."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (np.nan, 0.0)

    if estimator == "mean":
        center = float(np.mean(arr))
    elif estimator == "median":
        center = float(np.median(arr))
    else:
        raise ValueError(f"Unsupported estimator '{estimator}'. Use 'mean' or 'median'.")

    if errorbar is None or errorbar == "none" or len(arr) < 2:
        return (center, 0.0)

    eb = errorbar.lower()
    if eb == "sd":
        err = float(np.std(arr, ddof=1))
    elif eb == "sem":
        err = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    elif eb in ("ci", "ci95"):
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        t_crit = float(scipy_stats.t.ppf(0.975, df=len(arr) - 1))
        err = sem * t_crit
    else:
        raise ValueError(f"Unsupported errorbar '{errorbar}'. Use 'sd', 'sem', 'ci95', or None.")

    return (center, err)


def format_pvalue(p_val: float, style: str = "stars") -> str:
    """Format a p-value as significance stars or exact text."""
    if np.isnan(p_val):
        return "ns"
    if style == "exact":
        if p_val < 0.0001:
            return "p < 0.0001"
        return f"p = {p_val:.3g}"
    if p_val < 0.0001:
        return "****"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def compare_groups(
    group_a: Sequence[float] | pd.Series,
    group_b: Sequence[float] | pd.Series,
    test: str = "welch",
) -> float:
    """Run a two-sample hypothesis test between two replicate groups."""
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")

    if test == "welch":
        _, p_val = scipy_stats.ttest_ind(a, b, equal_var=False)
    elif test == "ttest":
        _, p_val = scipy_stats.ttest_ind(a, b, equal_var=True)
    elif test == "mannwhitney":
        _, p_val = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
    else:
        raise ValueError(f"Unsupported test '{test}'. Use 'welch', 'ttest', or 'mannwhitney'.")
    return float(p_val)


def add_significance_brackets(
    ax: Axes,
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    order: Sequence[Any],
    comparisons: Sequence[Sequence[Any]],
    test: str = "welch",
    label_style: str = "stars",
    preset: str | StylePreset | None = None,
) -> None:
    """Draw clean pairwise statistical significance brackets above categories on a vertical plot."""
    if not comparisons:
        return

    p = get_preset(preset)
    pos_map = {cat: idx for idx, cat in enumerate(order)}
    ymin, ymax = ax.get_ylim()
    y_range = max(ymax - ymin, 1e-6)

    # Start slightly above the highest data value or artist
    data_max = float(pd.to_numeric(data[y], errors="coerce").max())
    base_y = max(ymax * 0.96, data_max + 0.05 * y_range)
    step_h = 0.085 * y_range
    tip_h = 0.022 * y_range

    current_y = base_y
    drawn = 0
    for comp in comparisons:
        if len(comp) < 2:
            continue
        cat_a, cat_b = comp[0], comp[1]
        if cat_a not in pos_map or cat_b not in pos_map:
            continue

        x1, x2 = sorted((pos_map[cat_a], pos_map[cat_b]))
        if len(comp) >= 3 and isinstance(comp[2], str):
            label = comp[2]
        elif len(comp) >= 3 and isinstance(comp[2], (int, float)):
            label = format_pvalue(float(comp[2]), style=label_style)
        else:
            vals_a = data.loc[data[x] == cat_a, y]
            vals_b = data.loc[data[x] == cat_b, y]
            p_val = compare_groups(vals_a, vals_b, test=test)
            label = format_pvalue(p_val, style=label_style)

        bracket_y = current_y + tip_h
        ax.plot(
            [x1, x1, x2, x2],
            [current_y, bracket_y, bracket_y, current_y],
            color=THEME_COLORS["spine"],
            linewidth=max(0.85, p.spine_width * 0.9),
            clip_on=False,
        )
        ax.text(
            (x1 + x2) / 2.0,
            bracket_y + 0.008 * y_range,
            label,
            ha="center",
            va="bottom",
            fontsize=p.annotation_size,
            fontweight="bold" if "*" in label else "normal",
            color=THEME_COLORS["text"] if "*" in label else THEME_COLORS["muted"],
        )
        current_y += step_h
        drawn += 1

    if drawn > 0:
        ax.set_ylim(ymin, max(ymax, current_y + 0.06 * y_range))
