"""Config-driven figure renderer that turns YAML specs + CSV/TSV/JSON tables into figures."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from .io import load_data, load_yaml
from .layout import FigureCanvas
from .plots import (
    plot_bar,
    plot_box,
    plot_fragment_trace,
    plot_gc_bias,
    plot_heatmap,
    plot_line,
    plot_pie,
    plot_scatter,
    plot_stacked_bar,
    plot_violin,
)
from .style import use_style

PLOT_DISPATCH: dict[str, Callable[..., Any]] = {
    "bar": plot_bar,
    "barchart": plot_bar,
    "stacked_bar": plot_stacked_bar,
    "stacked": plot_stacked_bar,
    "pie": plot_pie,
    "donut": plot_pie,
    "box": plot_box,
    "boxplot": plot_box,
    "violin": plot_violin,
    "heatmap": plot_heatmap,
    "line": plot_line,
    "scatter": plot_scatter,
    "fragment_trace": plot_fragment_trace,
    "bioanalyzer": plot_fragment_trace,
    "gc_bias": plot_gc_bias,
}


def _merge_theme(spec: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Merge an optional external `theme` YAML file (shared palette, preset, color_map)."""
    theme_ref = spec.get("theme")
    if not theme_ref:
        return dict(spec)

    theme_path = Path(theme_ref)
    if not theme_path.is_absolute():
        theme_path = (base_dir / theme_path).resolve()
    theme_cfg = load_yaml(theme_path)

    merged = dict(theme_cfg)
    merged.update(spec)
    # Deep-merge color_map so spec overrides theme rather than wiping it
    if isinstance(theme_cfg.get("color_map"), Mapping) or isinstance(spec.get("color_map"), Mapping):
        cmap = dict(theme_cfg.get("color_map") or {})
        cmap.update(spec.get("color_map") or {})
        merged["color_map"] = cmap
    return merged


def _render_panel(
    panel_cfg: Mapping[str, Any],
    *,
    ax: Axes,
    base_dir: Path,
    default_data: str | None = None,
    default_filters: Mapping[str, Any] | None = None,
    preset: str,
    palette: str | Sequence[str] | None,
    color_map: Mapping[str, str] | None,
) -> None:
    """Render a single plot panel onto `ax` from a YAML panel config."""
    cfg = dict(panel_cfg)
    plot_type = str(cfg.pop("type", "")).lower()
    if plot_type not in PLOT_DISPATCH:
        supported = ", ".join(sorted(PLOT_DISPATCH.keys()))
        raise ValueError(f"Unsupported plot type '{plot_type}'. Supported types: {supported}")

    plot_fn = PLOT_DISPATCH[plot_type]
    if plot_type == "donut" and "donut" not in cfg:
        cfg["donut"] = True
    elif plot_type == "pie" and "donut" not in cfg:
        cfg["donut"] = False

    data_ref = cfg.pop("data", default_data)
    if not data_ref:
        raise ValueError(f"No 'data' path specified for '{plot_type}' panel.")
    sheet_name = cfg.pop("sheet_name", 0)
    filters = cfg.pop("filters", default_filters)
    df = load_data(data_ref, base_dir=base_dir, sheet_name=sheet_name, filters=filters)

    # Merge panel-level color_map on top of figure-level color_map
    panel_cmap = dict(color_map or {})
    if isinstance(cfg.get("color_map"), Mapping):
        panel_cmap.update(cfg.pop("color_map"))

    panel_palette = cfg.pop("palette", palette)

    # Convert list xlim/ylim from YAML into tuples
    for lim_key in ("xlim", "ylim"):
        if lim_key in cfg and isinstance(cfg[lim_key], list):
            cfg[lim_key] = tuple(cfg[lim_key])

    # Validate arguments against target function signature
    sig = inspect.signature(plot_fn)
    valid_params = set(sig.parameters.keys())
    unknown = [k for k in cfg.keys() if k not in valid_params]
    if unknown:
        raise ValueError(
            f"Unknown option(s) {unknown} for plot type '{plot_type}'. "
            f"Valid options: {sorted(valid_params - {'data', 'ax'})}"
        )

    call_kwargs: dict[str, Any] = dict(cfg)
    if "palette" in valid_params:
        call_kwargs["palette"] = panel_palette
    if "color_map" in valid_params:
        call_kwargs["color_map"] = panel_cmap or None
    if "preset" in valid_params:
        call_kwargs["preset"] = preset
    call_kwargs["ax"] = ax

    plot_fn(df, **call_kwargs)


def render_spec(
    spec_path: str | Path,
    *,
    preset_override: str | None = None,
    output_override: str | Path | None = None,
    formats_override: Sequence[str] | None = None,
    dpi_override: int | None = None,
    close: bool = True,
) -> list[Path]:
    """Render a single-panel or multi-panel figure from a YAML specification file.

    Returns a list of saved output file paths.
    """
    spec_file = Path(spec_path).resolve()
    base_dir = spec_file.parent
    raw_spec = load_yaml(spec_file)
    spec = _merge_theme(raw_spec, base_dir)

    preset = preset_override or spec.get("preset", "slide_wide")
    palette = spec.get("palette", "scientific")
    font_family = spec.get("font_family")
    color_map = spec.get("color_map")

    figsize_cfg = spec.get("figsize")
    figsize = tuple(figsize_cfg) if figsize_cfg is not None else None

    is_multipanel = "panels" in spec and isinstance(spec["panels"], list)

    with use_style(preset=preset, palette=palette, font_family=font_family, color_map=color_map):
        if is_multipanel:
            layout_cfg = spec.get("layout", {}) or {}
            panels = spec["panels"]
            nrows = int(layout_cfg.get("nrows", 1))
            ncols = int(layout_cfg.get("ncols", len(panels)))
            canvas = FigureCanvas(
                nrows=nrows,
                ncols=ncols,
                preset=preset,
                figsize=figsize,
                sharex=layout_cfg.get("sharex", False),
                sharey=layout_cfg.get("sharey", False),
                width_ratios=layout_cfg.get("width_ratios"),
                height_ratios=layout_cfg.get("height_ratios"),
            )

            default_data = spec.get("data")
            default_filters = spec.get("filters")

            for idx, panel_cfg in enumerate(panels):
                if idx >= len(canvas.axes):
                    raise ValueError(
                        f"Spec defines {len(panels)} panels but layout is {nrows}x{ncols} "
                        f"({len(canvas.axes)} slots)."
                    )
                _render_panel(
                    panel_cfg,
                    ax=canvas.ax(idx),
                    base_dir=base_dir,
                    default_data=default_data,
                    default_filters=default_filters,
                    preset=preset,
                    palette=palette,
                    color_map=color_map,
                )

            # Hide any unused subplot slots
            for extra_idx in range(len(panels), len(canvas.axes)):
                canvas.ax(extra_idx).set_visible(False)

            panel_labels = layout_cfg.get("panel_labels", True)
            if panel_labels is True:
                canvas.add_panel_labels(case=layout_cfg.get("panel_label_case", "upper"))
            elif isinstance(panel_labels, list):
                canvas.add_panel_labels(labels=panel_labels)

            if layout_cfg.get("shared_legend"):
                canvas.add_shared_legend(
                    loc=layout_cfg.get("shared_legend_loc", "outside upper center"),
                    ncol=layout_cfg.get("shared_legend_ncol"),
                    title=layout_cfg.get("shared_legend_title"),
                )
        else:
            plot_cfg = spec.get("plot")
            if not isinstance(plot_cfg, Mapping):
                raise ValueError(
                    f"Spec {spec_file.name} must contain either a 'plot' mapping or a 'panels' list."
                )
            canvas = FigureCanvas(1, 1, preset=preset, figsize=figsize)
            _render_panel(
                plot_cfg,
                ax=canvas.ax(0),
                base_dir=base_dir,
                default_data=spec.get("data"),
                default_filters=spec.get("filters"),
                preset=preset,
                palette=palette,
                color_map=color_map,
            )

        if spec.get("title"):
            canvas.set_header(spec["title"], subtitle=spec.get("subtitle"))
        if spec.get("footer"):
            canvas.add_footer(spec["footer"])

        # Resolve output path & formats
        out_cfg = spec.get("output", {}) or {}
        if isinstance(out_cfg, str):
            out_cfg = {"path": out_cfg}

        if output_override is not None:
            out_path = Path(output_override)
        elif out_cfg.get("path"):
            raw_out = Path(out_cfg["path"])
            out_path = raw_out if raw_out.is_absolute() else (base_dir / raw_out).resolve()
        else:
            out_path = base_dir / f"{spec_file.stem}"

        formats = formats_override if formats_override is not None else out_cfg.get("formats")
        dpi = dpi_override if dpi_override is not None else out_cfg.get("dpi")
        transparent = bool(out_cfg.get("transparent", False))

        saved = canvas.save(
            out_path,
            formats=formats,
            dpi=dpi,
            transparent=transparent,
            close=close,
        )
        if close:
            plt.close(canvas.fig)
        return saved
