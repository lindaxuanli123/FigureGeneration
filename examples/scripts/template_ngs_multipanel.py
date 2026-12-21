"""Example Python template: build the SAME multi-panel NGS figure for both
a 16:9 project update slide AND a double-column scientific publication.

Run from the project root:
    python examples/scripts/template_ngs_multipanel.py
"""

from pathlib import Path

import figgen

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "from_python"

COLOR_MAP = {
    "Standard Kit": "#718096",
    "Enz-Frag v1": "#E69F00",
    "Ligation-Opt": "#2B6CB0",
    "Combined-Opt": "#009E73",
}
ORDER = ["Standard Kit", "Enz-Frag v1", "Ligation-Opt", "Combined-Opt"]


def build_summary_figure(preset: str, out_stem: Path, formats: list[str]) -> list[Path]:
    df_yield = figgen.load_data(DATA_DIR / "ngs_yield_comparison.csv", filters={"input_dna": "10 ng"})
    df_qc = figgen.load_data(DATA_DIR / "ngs_fragment_qc.csv")
    df_pcr = figgen.load_data(DATA_DIR / "ngs_pcr_titration.csv")
    df_mat = figgen.load_data(DATA_DIR / "ngs_ligation_matrix.csv")

    with figgen.use_style(preset=preset, palette="scientific", color_map=COLOR_MAP):
        canvas = figgen.create_figure(nrows=2, ncols=2, preset=preset)
        rot = 20 if preset.startswith("pub") else 0

        figgen.plot_bar(
            df_yield,
            x="protocol",
            y="library_yield_ng",
            order=ORDER,
            show_points=True,
            show_values=True,
            value_fmt="{:.0f}",
            title="Library Yield (10 ng)",
            xlabel="",
            ylabel="Yield (ng)",
            xtick_rotation=rot,
            reference_lines=[{"axis": "y", "value": 150, "label": "Min QC"}],
            ax=canvas.ax(0),
        )

        figgen.plot_violin(
            df_qc,
            x="protocol",
            y="duplication_pct",
            order=ORDER,
            inner="box",
            show_points=True,
            title="PCR Duplication Rate",
            xlabel="",
            ylabel="Duplication (%)",
            xtick_rotation=rot,
            reference_lines=[{"axis": "y", "value": 10, "label": "≤ 10%"}],
            ax=canvas.ax(1),
        )

        figgen.plot_line(
            df_pcr,
            x="pcr_cycles",
            y="library_yield_nM",
            hue="protocol",
            hue_order=["Standard Kit", "Ligation-Opt", "Combined-Opt"],
            errorbar="sd",
            title="PCR Cycle Titration",
            xlabel="PCR Cycles",
            ylabel="Yield (nM)",
            legend_title="",
            legend_loc="upper left",
            ax=canvas.ax(2),
        )

        figgen.plot_heatmap(
            df_mat,
            index="ligation_time_min",
            columns="adapter_ratio",
            values="conversion_pct",
            row_order=["10 min", "15 min", "20 min", "30 min", "45 min"],
            col_order=["5:1", "10:1", "15:1", "20:1", "30:1"],
            cmap="YlGnBu",
            annot=True,
            fmt=".0f",
            cbar_label="Conversion (%)",
            title="Ligation Matrix",
            xlabel="Adapter : Insert",
            ylabel="Time",
            ax=canvas.ax(3),
        )

        canvas.add_panel_labels()
        if preset.startswith("slide"):
            canvas.set_header(
                "NGS Library Prep Optimization — Summary",
                subtitle="Same plotting code renders cleanly for both slides and journal manuscripts",
            )
        return canvas.save(out_stem, formats=formats, close=True)


def main() -> None:
    slide_files = build_summary_figure("slide_full", OUT_DIR / "ngs_summary_slide", ["png", "svg"])
    pub_files = build_summary_figure("pub_double", OUT_DIR / "ngs_summary_publication", ["pdf", "png"])
    for p in slide_files + pub_files:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
