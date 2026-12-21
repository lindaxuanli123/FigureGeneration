"""Command-line interface for figgen: render YAML specs, scaffold templates, list presets/palettes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .spec import render_spec
from .style import PALETTES, PRESETS

STARTER_TEMPLATES: dict[str, str] = {
    "bar": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: bar
  x: protocol
  y: library_yield_ng
  estimator: mean
  errorbar: sd
  show_points: true
  show_values: true
  value_fmt: "{:.1f}"
  title: "Library Yield by Protocol"
  subtitle: "Mean ± SD with individual replicates"
  xlabel: ""
  ylabel: "Library Yield (ng)"
  reference_lines:
    - axis: y
      value: 150
      label: "Target ≥ 150 ng"
output:
  path: output/bar_chart
  formats: [png, svg]
""",
    "pie": """preset: slide_square
palette: ngs_qc
data: data.csv
plot:
  type: donut
  labels: read_category
  values: read_pct
  center_text: "48.2M\\nTotal Reads"
  value_unit: "%"
  title: "Sequencing Read Composition"
  subtitle: "Optimized Protocol B — NovaSeq QC"
output:
  path: output/read_composition
  formats: [png, svg]
""",
    "box": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: box
  x: protocol
  y: insert_size_bp
  show_points: true
  show_mean: true
  title: "Insert Size Distribution by Protocol"
  xlabel: ""
  ylabel: "Median Insert Size (bp)"
output:
  path: output/box_plot
  formats: [png, svg]
""",
    "violin": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: violin
  x: protocol
  y: duplication_pct
  inner: box
  show_points: true
  title: "PCR Duplication Rate Across Protocols"
  xlabel: ""
  ylabel: "Duplication Rate (%)"
output:
  path: output/violin_plot
  formats: [png, svg]
""",
    "heatmap": """preset: slide_square
data: data.csv
plot:
  type: heatmap
  index: ligation_time_min
  columns: adapter_ratio
  values: conversion_pct
  cmap: YlGnBu
  annot: true
  fmt: ".1f"
  cbar_label: "Conversion Efficiency (%)"
  title: "Adapter Ligation Optimization Matrix"
  xlabel: "Adapter : Insert Molar Ratio"
  ylabel: "Ligation Time (min)"
output:
  path: output/heatmap
  formats: [png, svg]
""",
    "line": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: line
  x: pcr_cycles
  y: library_yield_nM
  hue: protocol
  errorbar: sd
  markers: true
  title: "PCR Cycle Titration Curve"
  xlabel: "PCR Cycles"
  ylabel: "Library Concentration (nM)"
output:
  path: output/line_plot
  formats: [png, svg]
""",
    "scatter": """preset: slide_square
palette: scientific
data: data.csv
plot:
  type: scatter
  x: library_yield_nM
  y: duplication_pct
  hue: protocol
  label_col: run_id
  title: "Yield vs. Duplication Rate Trade-off"
  xlabel: "Library Yield (nM)"
  ylabel: "Duplication Rate (%)"
output:
  path: output/scatter_plot
  formats: [png, svg]
""",
    "stacked_bar": """preset: slide_wide
palette: ngs_qc
data: data.csv
plot:
  type: stacked_bar
  x: protocol
  y: read_pct
  hue: read_category
  normalize: true
  show_values: true
  title: "Read Fate Composition Across Protocols"
  xlabel: ""
  ylabel: "Read Composition (%)"
output:
  path: output/stacked_composition
  formats: [png, svg]
""",
    "fragment_trace": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: fragment_trace
  x: fragment_size_bp
  y: signal_fu
  hue: protocol
  dimer_region: [115, 160]
  target_region: [260, 400]
  annotate_peaks: true
  title: "Bioanalyzer Fragment Size Distribution"
  xlabel: "Fragment Size (bp)"
  ylabel: "Fluorescence Intensity (FU)"
output:
  path: output/fragment_trace
  formats: [png, svg]
""",
    "gc_bias": """preset: slide_wide
palette: scientific
data: data.csv
plot:
  type: gc_bias
  x: gc_pct
  y: norm_coverage
  hue: protocol
  gc_hist_col: genome_windows_pct
  errorbar: sd
  ideal_band: [0.8, 1.2]
  title: "GC Content Coverage Uniformity"
  xlabel: "GC Content (%)"
  ylabel: "Normalized Coverage (Relative to Mean)"
output:
  path: output/gc_bias_curve
  formats: [png, svg]
""",
    "multipanel": """preset: slide_full
palette: scientific
title: "NGS Library Prep Optimization — Project Update"
subtitle: "Summary across key QC metrics"
layout:
  nrows: 1
  ncols: 2
  panel_labels: true
panels:
  - data: data.csv
    type: bar
    x: protocol
    y: library_yield_ng
    title: "Library Yield"
    xlabel: ""
    ylabel: "Yield (ng)"
  - data: data.csv
    type: box
    x: protocol
    y: duplication_pct
    title: "PCR Duplication Rate"
    xlabel: ""
    ylabel: "Duplication (%)"
output:
  path: output/multipanel_summary
  formats: [png, svg]
""",
}


def _cmd_render(args: argparse.Namespace) -> int:
    saved = render_spec(
        args.spec,
        preset_override=args.preset,
        output_override=args.output,
        formats_override=args.formats,
        dpi_override=args.dpi,
    )
    for path in saved:
        print(f"Saved: {path}")
    return 0


def _cmd_render_all(args: argparse.Namespace) -> int:
    spec_dir = Path(args.directory)
    if not spec_dir.is_dir():
        print(f"Error: directory not found: {spec_dir}", file=sys.stderr)
        return 1

    yaml_files = sorted(
        p for p in spec_dir.iterdir()
        if p.suffix.lower() in {".yaml", ".yml"} and not p.name.startswith("_") and p.name != "theme.yaml"
    )
    if not yaml_files:
        print(f"No spec YAML files found in {spec_dir}", file=sys.stderr)
        return 1

    total_saved = 0
    for spec_file in yaml_files:
        out_override = None
        if args.out_dir:
            out_override = Path(args.out_dir) / spec_file.stem
        saved = render_spec(
            spec_file,
            preset_override=args.preset,
            output_override=out_override,
            formats_override=args.formats,
            dpi_override=args.dpi,
        )
        for p in saved:
            print(f"Saved: {p}")
            total_saved += 1

    print(f"Rendered {len(yaml_files)} spec(s) -> {total_saved} file(s).")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    template = STARTER_TEMPLATES[args.plot_type]
    dest = Path(args.output)
    if dest.exists() and not args.force:
        print(f"Error: {dest} already exists (pass --force to overwrite).", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template, encoding="utf-8")
    print(f"Created starter '{args.plot_type}' spec at: {dest}")
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    print(f"{'Preset':<14} {'Category':<14} {'Size (in)':<14} {'DPI':<5} Description")
    print("-" * 92)
    for name, p in PRESETS.items():
        size_str = f"{p.figsize[0]:.2f} x {p.figsize[1]:.2f}"
        print(f"{name:<14} {p.category:<14} {size_str:<14} {p.dpi:<5} {p.description}")
    return 0


def _cmd_palettes(_args: argparse.Namespace) -> int:
    for name, colors in PALETTES.items():
        print(f"{name:<14} {' '.join(colors)}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from .web import launch_ui

    data_dir = Path(args.data_dir) if args.data_dir else None
    launch_ui(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        data_dir=data_dir,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="figgen",
        description="Generate consistent experiment figures for project updates and scientific publications.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a single YAML figure spec.")
    p_render.add_argument("spec", help="Path to YAML figure specification.")
    p_render.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Override figure preset (e.g., slide_wide, pub_double).")
    p_render.add_argument("-o", "--output", help="Override output file path (stem or with extension).")
    p_render.add_argument("--formats", nargs="+", help="Override output formats (e.g., png svg pdf).")
    p_render.add_argument("--dpi", type=int, help="Override export DPI.")
    p_render.set_defaults(func=_cmd_render)

    p_all = sub.add_parser("render-all", help="Render all YAML figure specs in a directory.")
    p_all.add_argument("directory", help="Directory containing YAML spec files.")
    p_all.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Override preset for all specs.")
    p_all.add_argument("--out-dir", help="Override output directory for all rendered figures.")
    p_all.add_argument("--formats", nargs="+", help="Override output formats (e.g., png svg pdf).")
    p_all.add_argument("--dpi", type=int, help="Override export DPI.")
    p_all.set_defaults(func=_cmd_render_all)

    p_init = sub.add_parser("init", help="Create a starter YAML spec for a plot type.")
    p_init.add_argument("plot_type", choices=sorted(STARTER_TEMPLATES.keys()), help="Plot type to scaffold.")
    p_init.add_argument("output", help="Destination YAML file path.")
    p_init.add_argument("--force", action="store_true", help="Overwrite if file exists.")
    p_init.set_defaults(func=_cmd_init)

    p_presets = sub.add_parser("presets", help="List available presentation and publication presets.")
    p_presets.set_defaults(func=_cmd_presets)

    p_palettes = sub.add_parser("palettes", help="List available colorblind-safe palettes.")
    p_palettes.set_defaults(func=_cmd_palettes)

    p_ui = sub.add_parser("ui", help="Launch the interactive figgen Studio local web UI.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501).")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open the system browser.")
    p_ui.add_argument("--data-dir", help="Optional directory of CSV/TSV/JSON files to show in the dataset dropdown.")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
