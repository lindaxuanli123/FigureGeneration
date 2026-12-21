"""Example Python template: generating individual NGS optimization figures with consistent styling.

Run from the project root:
    python examples/scripts/template_single_plots.py
"""

from pathlib import Path

import figgen

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "from_python"

# 1. Register your project's consistent color map once — every plot inherits it!
PROTOCOL_COLORS = {
    "Standard Kit": "#718096",
    "Enz-Frag v1": "#E69F00",
    "Ligation-Opt": "#2B6CB0",
    "Combined-Opt": "#009E73",
}
PROTOCOL_ORDER = ["Standard Kit", "Enz-Frag v1", "Ligation-Opt", "Combined-Opt"]


def main() -> None:
    figgen.apply_style(preset="slide_wide", palette="scientific", color_map=PROTOCOL_COLORS)

    # Bar chart with replicates, error bars, QC threshold, and significance bracket
    df_yield = figgen.load_data(DATA_DIR / "ngs_yield_comparison.csv", filters={"input_dna": "10 ng"})
    fig, _ = figgen.plot_bar(
        df_yield,
        x="protocol",
        y="library_yield_ng",
        order=PROTOCOL_ORDER,
        show_points=True,
        show_values=True,
        value_fmt="{:.0f}",
        comparisons=[("Standard Kit", "Combined-Opt"), ("Ligation-Opt", "Combined-Opt")],
        title="NGS Library Yield at 10 ng DNA Input",
        subtitle="Mean ± SD with individual replicates (n = 5)",
        xlabel="",
        ylabel="Library Yield (ng)",
        reference_lines=[{"axis": "y", "value": 150, "label": "Min QC Target (150 ng)"}],
    )
    figgen.save_figure(fig, OUT_DIR / "yield_10ng_bar", formats=["png", "svg"], close=True)

    # Box plot of insert size distribution
    df_qc = figgen.load_data(DATA_DIR / "ngs_fragment_qc.csv")
    fig, _ = figgen.plot_box(
        df_qc,
        x="protocol",
        y="insert_size_bp",
        order=PROTOCOL_ORDER,
        show_points=True,
        show_mean=True,
        title="Insert Size Consistency Across Protocols",
        subtitle="Target 300 bp ± 15 bp for 2×150 paired-end sequencing",
        xlabel="",
        ylabel="Median Insert Size (bp)",
        reference_lines=[
            {"axis": "y", "value": 300, "label": "Target (300 bp)", "color": "#009E73", "label_pos": "left"}
        ],
    )
    figgen.save_figure(fig, OUT_DIR / "insert_size_box", formats=["png", "svg"], close=True)

    print(f"Saved Python template figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
