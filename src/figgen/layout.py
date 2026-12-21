"""Figure canvas, multi-panel layout, axis polish, QC reference lines, and multi-format export."""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .style import StylePreset, THEME_COLORS, get_preset


def add_reference_lines(
    ax: Axes,
    reference_lines: Sequence[Mapping[str, Any]] | None,
    preset: str | StylePreset | None = None,
) -> None:
    """Draw clean horizontal or vertical QC threshold / target reference lines.

    Each entry in `reference_lines` is a dict supporting:
      - axis: "y" (default, horizontal line) or "x" (vertical line)
      - value: numeric threshold value
      - label: optional short annotation text (e.g., "Target ≥ 10 nM")
      - color: line & text color (defaults to THEME_COLORS["threshold"])
      - linestyle: default "--"
      - linewidth: optional float
      - label_pos: "right" (default) or "left" for horizontal; "top" (default) or "bottom" for vertical
    """
    if not reference_lines:
        return

    p = get_preset(preset)
    for spec in reference_lines:
        axis = str(spec.get("axis", "y")).lower()
        value = float(spec["value"])
        label = spec.get("label")
        color = spec.get("color", THEME_COLORS["threshold"])
        linestyle = spec.get("linestyle", "--")
        linewidth = float(spec.get("linewidth", max(1.0, p.spine_width * 1.15)))
        alpha = float(spec.get("alpha", 0.85))
        label_pos = str(spec.get("label_pos", "right" if axis == "y" else "top")).lower()

        if axis == "y":
            ax.axhline(
                value,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                zorder=3,
            )
            if label:
                x_trans = ax.get_yaxis_transform()  # x in axes fraction [0, 1], y in data coords
                x_pos = 0.99 if label_pos == "right" else 0.01
                ha = "right" if label_pos == "right" else "left"
                ax.text(
                    x_pos,
                    value,
                    f" {label} ",
                    transform=x_trans,
                    color=color,
                    fontsize=p.annotation_size,
                    fontweight="medium",
                    ha=ha,
                    va="bottom",
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": THEME_COLORS["background"],
                        "edgecolor": "none",
                        "alpha": 0.82,
                    },
                    zorder=5,
                )
        elif axis == "x":
            ax.axvline(
                value,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                zorder=3,
            )
            if label:
                y_trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction [0, 1]
                y_pos = 0.98 if label_pos == "top" else 0.02
                va = "top" if label_pos == "top" else "bottom"
                ax.text(
                    value,
                    y_pos,
                    f" {label} ",
                    transform=y_trans,
                    color=color,
                    fontsize=p.annotation_size,
                    fontweight="medium",
                    ha="left",
                    va=va,
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": THEME_COLORS["background"],
                        "edgecolor": "none",
                        "alpha": 0.82,
                    },
                    zorder=5,
                )
        else:
            raise ValueError(f"Reference line 'axis' must be 'x' or 'y', got '{axis}'.")


def style_axes(
    ax: Axes,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    grid_axis: str | None = "y",
    xtick_rotation: float = 0,
    despine: bool = True,
    reference_lines: Sequence[Mapping[str, Any]] | None = None,
    preset: str | StylePreset | None = None,
) -> Axes:
    """Apply consistent titles, labels, subtle grids, spine styling, and reference lines to an Axes."""
    p = get_preset(preset)

    if title and subtitle:
        # Left-aligned editorial hierarchy when both title and subtitle are supplied
        pad = 22 if p.category == "presentation" else 14
        ax.set_title(
            title,
            loc="left",
            fontsize=p.title_size,
            fontweight="bold",
            color=THEME_COLORS["text"],
            pad=pad,
        )
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=p.subtitle_size,
            color=THEME_COLORS["muted"],
            ha="left",
            va="bottom",
        )
    elif title:
        ax.set_title(
            title,
            loc="left",
            fontsize=p.title_size,
            fontweight="bold",
            color=THEME_COLORS["text"],
        )

    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=p.label_size, fontweight="medium", color=THEME_COLORS["text"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=p.label_size, fontweight="medium", color=THEME_COLORS["text"])

    if xscale:
        ax.set_xscale(xscale)
    if yscale:
        ax.set_yscale(yscale)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=THEME_COLORS["grid"], linewidth=p.grid_width, alpha=0.9)
        ax.set_axisbelow(True)
    elif grid_axis in (None, "none", False):
        ax.grid(False)

    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(THEME_COLORS["spine"])
        ax.spines["bottom"].set_color(THEME_COLORS["spine"])
        ax.spines["left"].set_linewidth(p.spine_width)
        ax.spines["bottom"].set_linewidth(p.spine_width)

    if xtick_rotation:
        ha = "right" if 0 < abs(xtick_rotation) < 90 else "center"
        for label in ax.get_xticklabels():
            label.set_rotation(xtick_rotation)
            label.set_horizontalalignment(ha)

    if reference_lines:
        add_reference_lines(ax, reference_lines, preset=p)

    return ax


def add_panel_labels(
    axes: Sequence[Axes] | np.ndarray,
    labels: Sequence[str] | None = None,
    *,
    case: str = "upper",
    x_offset: float = -0.10,
    y_offset: float = 1.07,
    preset: str | StylePreset | None = None,
) -> None:
    """Add consistent publication/slide panel tags (A, B, C, ... or a, b, c, ...) to subplots."""
    p = get_preset(preset)
    flat_axes = list(np.ravel(axes))
    if labels is None:
        alphabet = string.ascii_uppercase if case == "upper" else string.ascii_lowercase
        labels = [alphabet[i] for i in range(len(flat_axes))]

    for ax, label in zip(flat_axes, labels):
        if not ax.get_visible():
            continue
        ax.text(
            x_offset,
            y_offset,
            label,
            transform=ax.transAxes,
            fontsize=p.panel_label_size,
            fontweight="bold",
            color=THEME_COLORS["text"],
            va="bottom",
            ha="left",
        )


def save_figure(
    fig: Figure,
    output_path: str | Path,
    *,
    formats: Sequence[str] | None = None,
    dpi: int | None = None,
    preset: str | StylePreset | None = None,
    transparent: bool = False,
    close: bool = False,
) -> list[Path]:
    """Save a Matplotlib figure to one or more formats with consistent high-res/vector settings.

    If `output_path` has a file extension (e.g. `out/yield.png`) and `formats` is None,
    saves only that format. If `output_path` has no extension (e.g. `out/yield`) or
    `formats` is explicitly provided (e.g. `["png", "svg", "pdf"]`), writes each format.
    """
    p = get_preset(preset)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_dpi = dpi if dpi is not None else p.dpi

    if formats is not None:
        fmt_list = [f.lstrip(".").lower() for f in formats]
        stem_path = out.with_suffix("") if out.suffix.lstrip(".").lower() in {"png", "svg", "pdf", "eps", "tif", "tiff", "jpg", "jpeg"} else out
    elif out.suffix:
        fmt_list = [out.suffix.lstrip(".").lower()]
        stem_path = out.with_suffix("")
    else:
        fmt_list = list(p.default_formats)
        stem_path = out

    saved: list[Path] = []
    for fmt in fmt_list:
        target = stem_path.with_suffix(f".{fmt}")
        fig.savefig(
            target,
            format=fmt,
            dpi=export_dpi,
            bbox_inches="tight",
            pad_inches=0.14 if p.category == "presentation" else 0.06,
            transparent=transparent,
            facecolor="none" if transparent else THEME_COLORS["background"],
        )
        saved.append(target)

    if close:
        plt.close(fig)
    return saved


class FigureCanvas:
    """High-level single or multi-panel figure wrapper for consistent decks and papers."""

    def __init__(
        self,
        nrows: int = 1,
        ncols: int = 1,
        *,
        preset: str | StylePreset | None = None,
        figsize: tuple[float, float] | None = None,
        sharex: bool | str = False,
        sharey: bool | str = False,
        width_ratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        constrained_layout: bool = True,
    ) -> None:
        self.preset = get_preset(preset)
        size = figsize or self.preset.figsize
        gridspec_kw: dict[str, Any] = {}
        if width_ratios is not None:
            gridspec_kw["width_ratios"] = list(width_ratios)
        if height_ratios is not None:
            gridspec_kw["height_ratios"] = list(height_ratios)

        self.fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=size,
            sharex=sharex,
            sharey=sharey,
            gridspec_kw=gridspec_kw or None,
            layout="constrained" if constrained_layout else None,
        )
        self.nrows = nrows
        self.ncols = ncols
        self._axes_grid = np.array(axes, dtype=object).reshape(nrows, ncols)
        self.axes: list[Axes] = list(self._axes_grid.ravel())
        self._has_header = False
        self._has_footer = False

    def _update_layout_margins(self) -> None:
        """Reserve clean top/bottom margins for figure header and footer in constrained_layout."""
        engine = self.fig.get_layout_engine()
        if engine is not None and hasattr(engine, "set"):
            top = 0.89 if self._has_header else 0.99
            bottom = 0.04 if self._has_footer else 0.01
            engine.set(rect=(0.01, bottom, 0.98, top - bottom))

    def ax(self, index: int | tuple[int, int] = 0) -> Axes:
        """Retrieve a subplot Axes by flat index or (row, col) tuple."""
        if isinstance(index, tuple):
            return self._axes_grid[index[0], index[1]]
        return self.axes[index]

    def set_header(self, title: str, subtitle: str | None = None) -> "FigureCanvas":
        """Add a consistent figure-level title and optional muted subtitle."""
        self._has_header = True
        self._update_layout_margins()
        title_size = self.preset.title_size * 1.12
        if subtitle:
            self.fig.text(
                0.015,
                0.985,
                title,
                fontsize=title_size,
                fontweight="bold",
                color=THEME_COLORS["text"],
                ha="left",
                va="top",
            )
            self.fig.text(
                0.015,
                0.940,
                subtitle,
                fontsize=self.preset.subtitle_size,
                color=THEME_COLORS["muted"],
                ha="left",
                va="top",
            )
        else:
            self.fig.text(
                0.015,
                0.985,
                title,
                fontsize=title_size,
                fontweight="bold",
                color=THEME_COLORS["text"],
                ha="left",
                va="top",
            )
        return self

    def add_panel_labels(
        self,
        labels: Sequence[str] | None = None,
        *,
        case: str = "upper",
        x_offset: float = -0.10,
        y_offset: float = 1.06,
    ) -> "FigureCanvas":
        """Tag every visible panel with A, B, C... (or a, b, c...)."""
        add_panel_labels(
            self.axes,
            labels=labels,
            case=case,
            x_offset=x_offset,
            y_offset=y_offset,
            preset=self.preset,
        )
        return self

    def add_footer(self, text: str) -> "FigureCanvas":
        """Add a subtle source/caption footer along the bottom-left of the figure."""
        self._has_footer = True
        self._update_layout_margins()
        self.fig.text(
            0.015,
            0.012,
            text,
            fontsize=self.preset.annotation_size * 0.92,
            color=THEME_COLORS["muted"],
            ha="left",
            va="bottom",
        )
        return self

    def add_shared_legend(
        self,
        *,
        loc: str = "outside upper center",
        ncol: int | None = None,
        title: str | None = None,
        remove_panel_legends: bool = True,
    ) -> "FigureCanvas":
        """Collect unique legend entries across all panels into one clean shared legend."""
        handles_by_label: dict[str, Any] = {}
        for ax in self.axes:
            handles, labels = ax.get_legend_handles_labels()
            for h, lbl in zip(handles, labels):
                if lbl and not lbl.startswith("_") and lbl not in handles_by_label:
                    handles_by_label[lbl] = h
            if remove_panel_legends and ax.get_legend() is not None:
                ax.get_legend().remove()

        if handles_by_label:
            n_cols = ncol or min(len(handles_by_label), 5)
            self.fig.legend(
                list(handles_by_label.values()),
                list(handles_by_label.keys()),
                loc=loc,
                ncol=n_cols,
                title=title,
                frameon=False,
                fontsize=self.preset.legend_size,
                title_fontsize=self.preset.legend_size,
            )
        return self

    def save(
        self,
        output_path: str | Path,
        *,
        formats: Sequence[str] | None = None,
        dpi: int | None = None,
        transparent: bool = False,
        close: bool = False,
    ) -> list[Path]:
        """Export the canvas to PNG/SVG/PDF with preset defaults."""
        return save_figure(
            self.fig,
            output_path,
            formats=formats,
            dpi=dpi,
            preset=self.preset,
            transparent=transparent,
            close=close,
        )


def create_figure(
    nrows: int = 1,
    ncols: int = 1,
    *,
    preset: str | StylePreset | None = None,
    figsize: tuple[float, float] | None = None,
    sharex: bool | str = False,
    sharey: bool | str = False,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
) -> FigureCanvas:
    """Create a FigureCanvas configured with the active or specified preset."""
    return FigureCanvas(
        nrows=nrows,
        ncols=ncols,
        preset=preset,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
    )
