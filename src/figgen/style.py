"""Consistent visual styling, colorblind-safe palettes, and figure presets.

Supports both project update presentation presets (16:9 widescreen, larger readable fonts)
and scientific publication presets (Nature/Cell/IEEE column widths, compact typography,
editable vector font embedding).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Sequence

import matplotlib as mpl
from cycler import cycler

# Colorblind-friendly & publication-grade palettes
PALETTES: dict[str, list[str]] = {
    "scientific": [
        "#2B6CB0",  # Steel blue
        "#009E73",  # Bluish green
        "#E69F00",  # Amber / orange
        "#D55E00",  # Vermillion
        "#805AD5",  # Muted purple
        "#38B2AC",  # Teal
        "#718096",  # Slate gray
        "#D53F8C",  # Magenta rose
    ],
    "okabe_ito": [
        "#0072B2",  # Blue
        "#E69F00",  # Orange
        "#009E73",  # Bluish green
        "#D55E00",  # Vermillion
        "#CC79A7",  # Reddish purple
        "#56B4E9",  # Sky blue
        "#F0E442",  # Yellow
        "#4B5563",  # Charcoal
    ],
    "tol_bright": [
        "#4477AA",  # Blue
        "#EE6677",  # Red
        "#228833",  # Green
        "#CCBB44",  # Yellow
        "#66CCEE",  # Cyan
        "#AA3377",  # Purple
        "#888888",  # Gray
    ],
    "tol_muted": [
        "#332288",  # Indigo
        "#88CCEE",  # Cyan
        "#44AA99",  # Teal
        "#117733",  # Green
        "#999933",  # Olive
        "#DDCC77",  # Sand
        "#CC6677",  # Rose
        "#882255",  # Wine
        "#AA4499",  # Purple
    ],
    "nature": [
        "#3C5488",  # NPG Indigo
        "#E64B35",  # NPG Vermillion
        "#00A087",  # NPG Teal
        "#4DBBD5",  # NPG Sky
        "#F39B7F",  # NPG Salmon
        "#8491B4",  # NPG Slate blue
        "#91D1C2",  # NPG Mint
        "#7E6148",  # NPG Brown
    ],
    "ngs_qc": [
        "#009E73",  # Pass / Uniquely Mapped (Green)
        "#2B6CB0",  # Primary / Good (Blue)
        "#E69F00",  # Warning / Duplicates (Amber)
        "#D55E00",  # Issue / Adapter Dimers (Vermillion)
        "#805AD5",  # Off-target / Other (Purple)
        "#94A3B8",  # Unmapped / Control (Neutral Slate)
    ],
}

# Neutral semantic colors used across chrome (text, spines, grid, threshold lines)
THEME_COLORS: dict[str, str] = {
    "text": "#1F2937",        # Dark charcoal (softer and cleaner than pure black)
    "muted": "#6B7280",       # Subtitle / caption / secondary labels
    "spine": "#4B5563",       # Axis spines & ticks
    "grid": "#E5E7EB",        # Subtle light gray gridlines
    "background": "#FFFFFF",  # Crisp white canvas
    "accent": "#2B6CB0",      # Highlight accent
    "threshold": "#DC2626",   # QC threshold / target line
    "target_zone": "#10B981", # Optimal target region shading
}


@dataclass(frozen=True)
class StylePreset:
    """Typography, sizing, stroke weight, and export settings for a figure target."""

    name: str
    category: str  # "presentation" or "publication"
    description: str
    figsize: tuple[float, float]  # (width, height) in inches
    dpi: int
    title_size: float
    subtitle_size: float
    label_size: float
    tick_size: float
    legend_size: float
    annotation_size: float
    panel_label_size: float
    line_width: float
    marker_size: float
    spine_width: float
    grid_width: float
    bar_edge_width: float
    font_family: str = "sans-serif"
    default_formats: tuple[str, ...] = ("png", "svg")


PRESETS: dict[str, StylePreset] = {
    # --- Presentation / Project Update Presets (16:9 slide friendly) ---
    "slide_wide": StylePreset(
        name="slide_wide",
        category="presentation",
        description="16:9 slide content area (11.0 x 6.0 in) — ideal for project update decks",
        figsize=(11.0, 6.0),
        dpi=300,
        title_size=16.0,
        subtitle_size=12.0,
        label_size=13.0,
        tick_size=11.5,
        legend_size=11.5,
        annotation_size=10.5,
        panel_label_size=15.0,
        line_width=2.4,
        marker_size=7.0,
        spine_width=1.2,
        grid_width=0.8,
        bar_edge_width=0.9,
        default_formats=("png", "svg"),
    ),
    "slide_full": StylePreset(
        name="slide_full",
        category="presentation",
        description="Full 16:9 widescreen slide (13.33 x 7.5 in) — ideal for 2x2 multi-panel dashboards",
        figsize=(13.33, 7.5),
        dpi=300,
        title_size=17.5,
        subtitle_size=12.5,
        label_size=13.5,
        tick_size=11.5,
        legend_size=11.5,
        annotation_size=10.5,
        panel_label_size=16.0,
        line_width=2.4,
        marker_size=7.0,
        spine_width=1.2,
        grid_width=0.8,
        bar_edge_width=0.9,
        default_formats=("png", "svg"),
    ),
    "slide_half": StylePreset(
        name="slide_half",
        category="presentation",
        description="Half-slide panel (6.2 x 5.2 in) — fits two plots side by side on a 16:9 slide",
        figsize=(6.2, 5.2),
        dpi=300,
        title_size=14.5,
        subtitle_size=11.0,
        label_size=12.5,
        tick_size=11.0,
        legend_size=10.5,
        annotation_size=10.0,
        panel_label_size=14.0,
        line_width=2.2,
        marker_size=6.5,
        spine_width=1.1,
        grid_width=0.75,
        bar_edge_width=0.85,
        default_formats=("png", "svg"),
    ),
    "slide_square": StylePreset(
        name="slide_square",
        category="presentation",
        description="Square slide figure (6.4 x 6.0 in) — ideal for heatmaps, donut/pie, and scatter plots",
        figsize=(6.4, 6.0),
        dpi=300,
        title_size=15.0,
        subtitle_size=11.5,
        label_size=12.5,
        tick_size=11.0,
        legend_size=11.0,
        annotation_size=10.5,
        panel_label_size=14.5,
        line_width=2.2,
        marker_size=6.8,
        spine_width=1.1,
        grid_width=0.75,
        bar_edge_width=0.85,
        default_formats=("png", "svg"),
    ),
    # --- Scientific Publication Presets (Nature / Cell / Science / IEEE) ---
    "pub_single": StylePreset(
        name="pub_single",
        category="publication",
        description="Journal single-column (3.5 x 2.8 in / ~89 mm) — Nature/Science/Cell single column",
        figsize=(3.5, 2.8),
        dpi=600,
        title_size=9.5,
        subtitle_size=7.5,
        label_size=8.5,
        tick_size=7.5,
        legend_size=7.2,
        annotation_size=6.8,
        panel_label_size=10.5,
        line_width=1.4,
        marker_size=4.2,
        spine_width=0.75,
        grid_width=0.5,
        bar_edge_width=0.6,
        default_formats=("pdf", "svg", "png"),
    ),
    "pub_1.5col": StylePreset(
        name="pub_1.5col",
        category="publication",
        description="Journal 1.5-column (5.3 x 3.8 in / ~135 mm)",
        figsize=(5.3, 3.8),
        dpi=600,
        title_size=10.0,
        subtitle_size=8.0,
        label_size=9.0,
        tick_size=8.0,
        legend_size=7.8,
        annotation_size=7.2,
        panel_label_size=11.0,
        line_width=1.5,
        marker_size=4.5,
        spine_width=0.8,
        grid_width=0.55,
        bar_edge_width=0.65,
        default_formats=("pdf", "svg", "png"),
    ),
    "pub_double": StylePreset(
        name="pub_double",
        category="publication",
        description="Journal double-column (7.2 x 4.8 in / ~183 mm) — Nature/Cell full-width multi-panel",
        figsize=(7.2, 4.8),
        dpi=600,
        title_size=10.5,
        subtitle_size=8.5,
        label_size=9.0,
        tick_size=8.0,
        legend_size=8.0,
        annotation_size=7.5,
        panel_label_size=11.5,
        line_width=1.6,
        marker_size=4.8,
        spine_width=0.85,
        grid_width=0.55,
        bar_edge_width=0.65,
        default_formats=("pdf", "svg", "png"),
    ),
    "pub_square": StylePreset(
        name="pub_square",
        category="publication",
        description="Journal single-column square (3.5 x 3.5 in) — heatmaps, scatter, pie/donut",
        figsize=(3.5, 3.5),
        dpi=600,
        title_size=9.5,
        subtitle_size=7.5,
        label_size=8.5,
        tick_size=7.5,
        legend_size=7.2,
        annotation_size=6.8,
        panel_label_size=10.5,
        line_width=1.4,
        marker_size=4.2,
        spine_width=0.75,
        grid_width=0.5,
        bar_edge_width=0.6,
        default_formats=("pdf", "svg", "png"),
    ),
}

# Module-level active configuration state
_ACTIVE_PRESET: StylePreset = PRESETS["slide_wide"]
_ACTIVE_PALETTE_NAME: str = "scientific"
_GLOBAL_COLOR_MAP: dict[str, str] = {}


def get_preset(preset: str | StylePreset | None = None) -> StylePreset:
    """Resolve a preset name or StylePreset instance (defaults to currently active preset)."""
    if preset is None:
        return _ACTIVE_PRESET
    if isinstance(preset, StylePreset):
        return preset
    if preset not in PRESETS:
        available = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {available}")
    return PRESETS[preset]


def get_palette(palette: str | Sequence[str] | None = None) -> list[str]:
    """Return a list of hex color codes for a named palette or custom sequence."""
    if palette is None:
        return list(PALETTES[_ACTIVE_PALETTE_NAME])
    if isinstance(palette, str):
        if palette not in PALETTES:
            available = ", ".join(sorted(PALETTES.keys()))
            raise ValueError(f"Unknown palette '{palette}'. Available palettes: {available}")
        return list(PALETTES[palette])
    return list(palette)


def set_color_map(mapping: Mapping[str, str], *, clear: bool = False) -> None:
    """Register consistent category/condition-to-color mappings across all figures.

    Example:
        figgen.set_color_map({
            "Control": "#718096",
            "Protocol A": "#2B6CB0",
            "Protocol B": "#009E73",
            "Protocol C": "#E69F00",
        })
    """
    if clear:
        _GLOBAL_COLOR_MAP.clear()
    _GLOBAL_COLOR_MAP.update({str(k): str(v) for k, v in mapping.items()})


def get_color_map() -> dict[str, str]:
    """Return a copy of the currently registered global color map."""
    return dict(_GLOBAL_COLOR_MAP)


def clear_color_map() -> None:
    """Clear all globally registered category color mappings."""
    _GLOBAL_COLOR_MAP.clear()


def resolve_colors(
    categories: Sequence[Any],
    palette: str | Sequence[str] | None = None,
    color_map: Mapping[str, str] | None = None,
) -> dict[Any, str]:
    """Assign consistent colors to categories, honoring per-call and global color maps.

    Priority:
      1. Explicit `color_map` passed to the plot function / YAML spec
      2. Global color map set via `set_color_map()`
      3. Next unused color from the selected palette (cycling if > len(palette))
    """
    pal = get_palette(palette)
    merged_map = dict(_GLOBAL_COLOR_MAP)
    if color_map:
        merged_map.update({str(k): str(v) for k, v in color_map.items()})

    used_colors = {c.lower() for c in merged_map.values()}
    available_cycle = [c for c in pal if c.lower() not in used_colors] or list(pal)

    result: dict[Any, str] = {}
    fallback_idx = 0
    for cat in categories:
        if cat in result:
            continue
        key = str(cat)
        if key in merged_map:
            result[cat] = merged_map[key]
        else:
            result[cat] = available_cycle[fallback_idx % len(available_cycle)]
            fallback_idx += 1
    return result


def build_rcparams(
    preset: str | StylePreset = "slide_wide",
    palette: str | Sequence[str] | None = None,
    font_family: str | None = None,
) -> dict[str, Any]:
    """Construct Matplotlib rcParams dictionary for a given preset and palette."""
    p = get_preset(preset)
    colors = get_palette(palette)
    family = font_family or p.font_family

    sans_fonts = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    serif_fonts = ["Georgia", "Times New Roman", "DejaVu Serif"]

    return {
        # Canvas & Export
        "figure.figsize": p.figsize,
        "figure.dpi": 150,  # Crisp interactive/preview rendering
        "savefig.dpi": p.dpi,
        "savefig.facecolor": THEME_COLORS["background"],
        "savefig.edgecolor": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12 if p.category == "presentation" else 0.06,
        "figure.facecolor": THEME_COLORS["background"],
        "axes.facecolor": THEME_COLORS["background"],
        # Editable vector fonts in PDF / EPS / SVG (essential for Illustrator / PowerPoint)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # Typography
        "font.family": family,
        "font.sans-serif": sans_fonts,
        "font.serif": serif_fonts,
        "font.size": p.tick_size,
        "text.color": THEME_COLORS["text"],
        "axes.titlesize": p.title_size,
        "axes.titleweight": "bold",
        "axes.titlepad": 12.0 if p.category == "presentation" else 7.0,
        "axes.labelsize": p.label_size,
        "axes.labelweight": "medium",
        "axes.labelpad": 8.0 if p.category == "presentation" else 5.0,
        "axes.labelcolor": THEME_COLORS["text"],
        "xtick.labelsize": p.tick_size,
        "ytick.labelsize": p.tick_size,
        "xtick.color": THEME_COLORS["text"],
        "ytick.color": THEME_COLORS["text"],
        # Spines & Ticks
        "axes.edgecolor": THEME_COLORS["spine"],
        "axes.linewidth": p.spine_width,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": p.spine_width,
        "ytick.major.width": p.spine_width,
        "xtick.major.size": 4.5 if p.category == "presentation" else 3.2,
        "ytick.major.size": 4.5 if p.category == "presentation" else 3.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        # Subtle Grid
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": THEME_COLORS["grid"],
        "grid.linewidth": p.grid_width,
        "grid.linestyle": "-",
        "grid.alpha": 0.9,
        # Color Cycle & Lines
        "axes.prop_cycle": cycler(color=colors),
        "lines.linewidth": p.line_width,
        "lines.markersize": p.marker_size,
        "patch.edgecolor": THEME_COLORS["background"],
        "patch.linewidth": p.bar_edge_width,
        # Legend
        "legend.fontsize": p.legend_size,
        "legend.title_fontsize": p.legend_size,
        "legend.frameon": False,
        "legend.loc": "best",
        "legend.borderpad": 0.4,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        # Math text matches body font
        "mathtext.default": "regular",
    }


def apply_style(
    preset: str | StylePreset = "slide_wide",
    palette: str | Sequence[str] | None = "scientific",
    font_family: str | None = None,
    color_map: Mapping[str, str] | None = None,
) -> StylePreset:
    """Globally apply a figgen preset and palette to Matplotlib."""
    global _ACTIVE_PRESET, _ACTIVE_PALETTE_NAME
    p = get_preset(preset)
    if font_family is not None:
        p = replace(p, font_family=font_family)
    _ACTIVE_PRESET = p
    if isinstance(palette, str):
        _ACTIVE_PALETTE_NAME = palette
    if color_map is not None:
        set_color_map(color_map)
    mpl.rcParams.update(build_rcparams(p, palette=palette, font_family=font_family))
    return p


@contextmanager
def use_style(
    preset: str | StylePreset = "slide_wide",
    palette: str | Sequence[str] | None = None,
    font_family: str | None = None,
    color_map: Mapping[str, str] | None = None,
) -> Iterator[StylePreset]:
    """Context manager to temporarily apply a style preset, palette, and optional color map."""
    global _ACTIVE_PRESET, _ACTIVE_PALETTE_NAME
    prev_preset = _ACTIVE_PRESET
    prev_palette = _ACTIVE_PALETTE_NAME
    prev_map = dict(_GLOBAL_COLOR_MAP)

    p = get_preset(preset)
    if font_family is not None:
        p = replace(p, font_family=font_family)

    rc = build_rcparams(p, palette=palette or prev_palette, font_family=font_family)
    try:
        _ACTIVE_PRESET = p
        if isinstance(palette, str):
            _ACTIVE_PALETTE_NAME = palette
        if color_map is not None:
            _GLOBAL_COLOR_MAP.update({str(k): str(v) for k, v in color_map.items()})
        with mpl.rc_context(rc):
            yield p
    finally:
        _ACTIVE_PRESET = prev_preset
        _ACTIVE_PALETTE_NAME = prev_palette
        _GLOBAL_COLOR_MAP.clear()
        _GLOBAL_COLOR_MAP.update(prev_map)
