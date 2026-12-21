"""figgen — Consistent figure generation for project update meetings and scientific publications."""

from .io import apply_filters, load_data, load_yaml
from .layout import (
    FigureCanvas,
    add_panel_labels,
    add_reference_lines,
    create_figure,
    save_figure,
    style_axes,
)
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
from .spec import render_spec
from .stats import add_significance_brackets, compare_groups, compute_summary, format_pvalue
from .style import (
    PALETTES,
    PRESETS,
    THEME_COLORS,
    StylePreset,
    apply_style,
    clear_color_map,
    get_color_map,
    get_palette,
    get_preset,
    resolve_colors,
    set_color_map,
    use_style,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PALETTES",
    "PRESETS",
    "THEME_COLORS",
    "StylePreset",
    "apply_style",
    "use_style",
    "get_preset",
    "get_palette",
    "set_color_map",
    "get_color_map",
    "clear_color_map",
    "resolve_colors",
    "FigureCanvas",
    "create_figure",
    "style_axes",
    "add_reference_lines",
    "add_panel_labels",
    "save_figure",
    "plot_bar",
    "plot_stacked_bar",
    "plot_pie",
    "plot_box",
    "plot_violin",
    "plot_heatmap",
    "plot_line",
    "plot_scatter",
    "plot_fragment_trace",
    "plot_gc_bias",
    "compute_summary",
    "compare_groups",
    "format_pvalue",
    "add_significance_brackets",
    "load_data",
    "load_yaml",
    "apply_filters",
    "render_spec",
]
