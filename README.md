# `figgen` — Consistent Experiment Figure Generation Toolkit

A Python toolkit (Matplotlib + Seaborn) for generating clean, visually consistent figures from experimental results — built for **project update slides (16:9)** and **scientific publications**, with built-in templates tailored for **NGS library prep optimization**.

## Key Features

- **Two workflows, one visual language**:
  - **Importable Python library** (`import figgen`) for scripts & notebooks.
  - **Config-driven CLI** (`figgen render spec.yaml`) to turn CSV / TSV / Excel / JSON tables + YAML specs into figures without writing boilerplate plotting code.
- **Consistent condition-to-color mapping**: Define your protocol/condition colors once (in `theme.yaml` or `figgen.set_color_map(...)`) so `Control`, `Protocol A`, `Protocol B`, etc. keep the exact same color across every bar chart, box plot, violin plot, line chart, and multi-panel slide.
- **Presentation & Publication presets**: Render the exact same plot or YAML spec at 16:9 widescreen slide proportions (`slide_wide`, `slide_full`, `slide_half`, `slide_square`) or journal column widths (`pub_single`, `pub_1.5col`, `pub_double`, `pub_square`) with editable TrueType fonts in PDF/SVG (`pdf.fonttype = 42`, `svg.fonttype = "none"`).
- **Complete plot suite**:
  - Bar, grouped bar, and **100% stacked composition bar charts** (SD / SEM / 95% CI error bars, individual replicate dots, value labels, pairwise significance brackets, QC threshold lines, multi-protocol read fate breakdown)
  - Pie & donut charts (non-overlapping side legend with percentages + values, optional center KPI metric)
  - Box plots (with replicate dot overlay, mean diamond, significance brackets)
  - Violin plots (with inner box/quartiles, replicate overlay, split violin support)
  - Annotated heatmaps (perceptually uniform colormaps, long-form or matrix input)
  - Line / titration curves (shaded error ribbons, markers)
  - Scatter / Pareto trade-off plots (bubble sizing, point labels, linear trendline + $R^2$, optimal target zone shading)
  - **Bioanalyzer / TapeStation fragment-size traces** (`plot_fragment_trace` with adapter-dimer & target-library shaded windows, optional peak normalization, automatic peak bp callouts)
  - **GC content coverage bias curves** (`plot_gc_bias` with SD/SEM/CI95 ribbons, `1.0×` ideal line, ±20% uniformity band, and optional background genome GC histogram)
  - Multi-panel composite layouts (`A`, `B`, `C`, `D` panel tags, figure headers & footers, shared legends)

---

## Setup

Using `uv` (recommended):

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or with standard `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Quickstart: Interactive Web UI (`figgen Studio`)

Launch the local browser-based Studio to upload CSV/TSV/JSON/Excel files, pick any of the 10 plot types, tweak colors live, export PNG/SVG/PDF, and copy reproducible YAML or Python code:

```bash
figgen ui
```

By default it runs at `http://127.0.0.1:8501` (customize with `--port 8080`, `--no-browser`, or `--data-dir /path/to/csvs`).

---

## Quickstart: Config-Driven CLI

Render all 11 included NGS optimization example specs (to `examples/output/`):

```bash
figgen render-all examples/specs
```

Render a single spec:

```bash
figgen render examples/specs/01_yield_barchart.yaml
```

Re-render the **exact same YAML spec** for a journal publication (double-column PDF + 600 DPI PNG):

```bash
figgen render examples/specs/08_ngs_update_dashboard.yaml \
  --preset pub_double \
  --formats pdf png \
  -o examples/output/08_ngs_publication
```

Scaffold a new starter spec for any plot type:

```bash
figgen init bar my_experiment.yaml
figgen init stacked_bar my_read_composition.yaml
figgen init fragment_trace my_bioanalyzer.yaml
figgen init gc_bias my_gc_uniformity.yaml
figgen init multipanel my_update_slide.yaml
```

List all available presets and palettes:

```bash
figgen presets
figgen palettes
```

---

## Quickstart: Python Library

```python
import figgen

# Register project-wide protocol colors once
figgen.apply_style(
    preset="slide_wide",
    palette="scientific",
    color_map={
        "Standard Kit": "#718096",
        "Enz-Frag v1": "#E69F00",
        "Ligation-Opt": "#2B6CB0",
        "Combined-Opt": "#009E73",
    },
)

df = figgen.load_data("examples/data/ngs_yield_comparison.csv", filters={"input_dna": "10 ng"})

fig, ax = figgen.plot_bar(
    df,
    x="protocol",
    y="library_yield_ng",
    order=["Standard Kit", "Enz-Frag v1", "Ligation-Opt", "Combined-Opt"],
    errorbar="sd",
    show_points=True,
    show_values=True,
    comparisons=[("Standard Kit", "Combined-Opt")],
    reference_lines=[{"axis": "y", "value": 150, "label": "Min QC Target (150 ng)"}],
    title="NGS Library Yield (10 ng Input)",
    subtitle="Mean ± SD with individual replicates (n = 5)",
    xlabel="",
    ylabel="Library Yield (ng)",
)
figgen.save_figure(fig, "examples/output/my_yield_bar", formats=["png", "svg"], close=True)
```

See [examples/scripts/template_single_plots.py](examples/scripts/template_single_plots.py) and [examples/scripts/template_ngs_multipanel.py](examples/scripts/template_ngs_multipanel.py) for complete reusable templates.

---

## Presets Reference

| Preset | Category | Dimensions (in) | DPI | Default Formats | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `slide_wide` | Presentation | `11.0 × 6.0` | 300 | PNG, SVG | Standard 16:9 slide single chart |
| `slide_full` | Presentation | `13.33 × 7.5` | 300 | PNG, SVG | Full 16:9 2×2 project update dashboard |
| `slide_half` | Presentation | `6.2 × 5.2` | 300 | PNG, SVG | Two side-by-side charts on one slide |
| `slide_square` | Presentation | `6.4 × 6.0` | 300 | PNG, SVG | Heatmaps, pie/donut, scatter plots |
| `pub_single` | Publication | `3.5 × 2.8` | 600 | PDF, SVG, PNG | Nature/Cell/Science single column (~89 mm) |
| `pub_1.5col` | Publication | `5.3 × 3.8` | 600 | PDF, SVG, PNG | 1.5-column journal figure (~135 mm) |
| `pub_double` | Publication | `7.2 × 4.8` | 600 | PDF, SVG, PNG | Full-width multi-panel figure (~183 mm) |
| `pub_square` | Publication | `3.5 × 3.5` | 600 | PDF, SVG, PNG | Single-column square heatmap / scatter |

---

## Running Tests

```bash
pytest
```
