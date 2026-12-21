"""Automated test suite for figgen library, YAML spec renderer, and CLI."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

matplotlib.use("Agg")

import figgen
from figgen.cli import main as cli_main

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
DATA_DIR = EXAMPLES_DIR / "data"
SPECS_DIR = EXAMPLES_DIR / "specs"


@pytest.fixture(autouse=True)
def _reset_state():
    figgen.clear_color_map()
    yield
    figgen.clear_color_map()
    plt.close("all")


def test_color_resolution_honors_global_and_override():
    figgen.set_color_map({"Control": "#718096", "Opt": "#009E73"})
    resolved = figgen.resolve_colors(["Control", "Opt", "NewCond"])
    assert resolved["Control"] == "#718096"
    assert resolved["Opt"] == "#009E73"
    assert resolved["NewCond"].startswith("#")
    assert resolved["NewCond"] not in {"#718096", "#009E73"}

    overridden = figgen.resolve_colors(["Control"], color_map={"Control": "#111111"})
    assert overridden["Control"] == "#111111"


@pytest.mark.parametrize("preset", ["slide_wide", "slide_full", "pub_single", "pub_double"])
def test_use_style_restores_previous_state(preset: str):
    figgen.apply_style("slide_wide", palette="scientific")
    with figgen.use_style(preset, palette="okabe_ito", color_map={"A": "#000000"}) as p:
        assert p.name == preset
        assert figgen.get_color_map()["A"] == "#000000"
    assert figgen.get_preset().name == "slide_wide"
    assert "A" not in figgen.get_color_map()


def test_all_core_plot_types_save_cleanly(tmp_path: Path):
    df_yield = figgen.load_data(DATA_DIR / "ngs_yield_comparison.csv")
    df_yield_10 = figgen.apply_filters(df_yield, {"input_dna": "10 ng"})
    df_fate = figgen.load_data(DATA_DIR / "ngs_read_fate.csv")
    df_qc = figgen.load_data(DATA_DIR / "ngs_fragment_qc.csv")
    df_mat = figgen.load_data(DATA_DIR / "ngs_ligation_matrix.csv")
    df_pcr = figgen.load_data(DATA_DIR / "ngs_pcr_titration.csv")
    df_trade = figgen.load_data(DATA_DIR / "ngs_tradeoff_summary.csv")

    with figgen.use_style("slide_wide"):
        # Bar (ungrouped + grouped + horizontal)
        fig, _ = figgen.plot_bar(
            df_yield_10,
            x="protocol",
            y="library_yield_ng",
            comparisons=[("Standard Kit", "Combined-Opt")],
            reference_lines=[{"axis": "y", "value": 150, "label": "Min QC"}],
        )
        paths = figgen.save_figure(fig, tmp_path / "bar", formats=["png", "svg"], close=True)
        assert all(p.exists() and p.stat().st_size > 1000 for p in paths)

        fig, _ = figgen.plot_bar(df_yield, x="input_dna", y="library_yield_ng", hue="protocol")
        figgen.save_figure(fig, tmp_path / "bar_grouped.png", close=True)
        assert (tmp_path / "bar_grouped.png").exists()

        fig, _ = figgen.plot_bar(df_yield_10, x="protocol", y="library_yield_ng", horizontal=True)
        figgen.save_figure(fig, tmp_path / "bar_horiz.png", close=True)
        assert (tmp_path / "bar_horiz.png").exists()

        # Pie & Donut
        fig, _ = figgen.plot_pie(df_fate, labels="read_category", values="read_pct", donut=True, center_text="48.2M")
        figgen.save_figure(fig, tmp_path / "donut.png", close=True)
        assert (tmp_path / "donut.png").exists()

        fig, _ = figgen.plot_pie(df_fate, labels="read_category", values="read_pct", donut=False)
        figgen.save_figure(fig, tmp_path / "pie.png", close=True)
        assert (tmp_path / "pie.png").exists()

        # Box
        fig, _ = figgen.plot_box(df_qc, x="protocol", y="insert_size_bp", show_mean=True, show_points=True)
        figgen.save_figure(fig, tmp_path / "box.png", close=True)
        assert (tmp_path / "box.png").exists()

        # Violin
        fig, _ = figgen.plot_violin(df_qc, x="protocol", y="duplication_pct", inner="box", show_points=True)
        figgen.save_figure(fig, tmp_path / "violin.png", close=True)
        assert (tmp_path / "violin.png").exists()

        # Heatmap
        fig, _ = figgen.plot_heatmap(
            df_mat,
            index="ligation_time_min",
            columns="adapter_ratio",
            values="conversion_pct",
            cbar_label="Conversion (%)",
        )
        figgen.save_figure(fig, tmp_path / "heatmap.png", close=True)
        assert (tmp_path / "heatmap.png").exists()

        # Line
        fig, _ = figgen.plot_line(df_pcr, x="pcr_cycles", y="library_yield_nM", hue="protocol", errorbar="sd")
        figgen.save_figure(fig, tmp_path / "line.png", close=True)
        assert (tmp_path / "line.png").exists()

        # Scatter
        fig, _ = figgen.plot_scatter(
            df_trade,
            x="library_yield_nM",
            y="duplication_pct",
            hue="protocol",
            size="adapter_dimer_pct",
            label_col="run_id",
            trendline=True,
            target_zone={"xmin": 55, "xmax": 68, "ymin": 4, "ymax": 10, "label": "Optimal"},
        )
        figgen.save_figure(fig, tmp_path / "scatter.png", close=True)
        assert (tmp_path / "scatter.png").exists()


def test_ngs_specific_plots_save_cleanly(tmp_path: Path):
    df_stack = figgen.load_data(DATA_DIR / "ngs_read_fate_by_protocol.csv")
    df_trace = figgen.load_data(DATA_DIR / "ngs_bioanalyzer_traces.csv")
    df_gc = figgen.load_data(DATA_DIR / "ngs_gc_bias.csv")

    with figgen.use_style("slide_wide"):
        # Stacked composition bar (vertical normalized + horizontal raw)
        fig, _ = figgen.plot_stacked_bar(
            df_stack,
            x="protocol",
            y="read_pct",
            hue="read_category",
            normalize=True,
        )
        figgen.save_figure(fig, tmp_path / "stacked_vert.png", close=True)
        assert (tmp_path / "stacked_vert.png").exists()

        fig, _ = figgen.plot_stacked_bar(
            df_stack,
            x="protocol",
            y="read_pct",
            hue="read_category",
            normalize=False,
            horizontal=True,
        )
        figgen.save_figure(fig, tmp_path / "stacked_horiz.png", close=True)
        assert (tmp_path / "stacked_horiz.png").exists()

        # Fragment trace (raw + max-normalized)
        fig, _ = figgen.plot_fragment_trace(
            df_trace,
            x="fragment_size_bp",
            y="signal_fu",
            hue="protocol",
            dimer_region=(115, 160),
            target_region=(260, 410),
            annotate_peaks=True,
        )
        figgen.save_figure(fig, tmp_path / "trace_raw.png", close=True)
        assert (tmp_path / "trace_raw.png").exists()

        fig, _ = figgen.plot_fragment_trace(
            df_trace,
            x="fragment_size_bp",
            y="signal_fu",
            hue="protocol",
            normalize="max",
        )
        figgen.save_figure(fig, tmp_path / "trace_norm.png", close=True)
        assert (tmp_path / "trace_norm.png").exists()

        # GC bias curve with background genome histogram
        fig, _ = figgen.plot_gc_bias(
            df_gc,
            x="gc_pct",
            y="norm_coverage",
            hue="protocol",
            gc_hist_col="genome_windows_pct",
            errorbar="sd",
        )
        figgen.save_figure(fig, tmp_path / "gc_bias.png", close=True)
        assert (tmp_path / "gc_bias.png").exists()


def test_cli_render_all_and_preset_override(tmp_path: Path):
    out_dir = tmp_path / "rendered"
    rc = cli_main(["render-all", str(SPECS_DIR), "--out-dir", str(out_dir), "--formats", "png"])
    assert rc == 0
    rendered_pngs = sorted(out_dir.glob("*.png"))
    assert len(rendered_pngs) == 11
    assert all(p.stat().st_size > 5000 for p in rendered_pngs)

    # Verify same spec can render to a publication PDF via CLI override
    pub_out = tmp_path / "pub_fig"
    rc_pub = cli_main([
        "render",
        str(SPECS_DIR / "01_yield_barchart.yaml"),
        "--preset",
        "pub_double",
        "--formats",
        "pdf",
        "-o",
        str(pub_out),
    ])
    assert rc_pub == 0
    assert (tmp_path / "pub_fig.pdf").exists()


def test_cli_init_and_info_commands(tmp_path: Path):
    for plot_type in ("bar", "stacked_bar", "fragment_trace", "gc_bias"):
        spec_path = tmp_path / f"starter_{plot_type}.yaml"
        assert cli_main(["init", plot_type, str(spec_path)]) == 0
        assert spec_path.exists()
    assert cli_main(["presets"]) == 0
    assert cli_main(["palettes"]) == 0


def test_web_ui_store_render_and_exports():
    from figgen.web import DatasetStore, describe_dataframe, render_payload_bytes

    store = DatasetStore(data_dir=DATA_DIR)
    examples = store.list_examples()
    assert len(examples) >= 9

    # Upload a synthetic CSV into memory
    csv_bytes = b"protocol,yield_ng\nCtrl,100\nCtrl,110\nOpt,210\nOpt,225\n"
    ds_id, df = store.add_upload("custom_exp.csv", csv_bytes)
    desc = describe_dataframe(ds_id, "custom_exp.csv", df)
    assert desc["rows"] == 4
    assert [c["name"] for c in desc["columns"]] == ["protocol", "yield_ng"]

    # Render PNG, SVG, PDF, and YAML from uploaded dataset
    payload = {
        "dataset_id": ds_id,
        "plot_type": "bar",
        "x": "protocol",
        "y": "yield_ng",
        "preset": "slide_wide",
        "palette": "scientific",
        "color_map": {"Ctrl": "#718096", "Opt": "#009E73"},
        "title": "Uploaded Experiment",
    }
    png_bytes, yaml_str, py_str = render_payload_bytes(store, payload, fmt="png", dpi=100)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert "type: bar" in yaml_str
    assert "figgen.plot_bar" in py_str

    svg_bytes, _, _ = render_payload_bytes(store, payload, fmt="svg")
    assert b"<svg" in svg_bytes

    pdf_bytes, _, _ = render_payload_bytes(store, payload, fmt="pdf")
    assert pdf_bytes.startswith(b"%PDF-")

    # Render built-in NGS example (Bioanalyzer fragment trace)
    trace_payload = {
        "dataset_id": "example:ngs_bioanalyzer_traces.csv",
        "plot_type": "fragment_trace",
        "x": "fragment_size_bp",
        "y": "signal_fu",
        "hue": "protocol",
        "dimer_min": 115,
        "dimer_max": 160,
        "target_min": 260,
        "target_max": 410,
    }
    trace_png, _, _ = render_payload_bytes(store, trace_payload, fmt="png", dpi=100)
    assert trace_png[:8] == b"\x89PNG\r\n\x1a\n"
