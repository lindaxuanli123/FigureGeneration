"""Interactive local web UI backend for figgen (`figgen ui`).

Serves the single-page Figure Studio UI and exposes JSON endpoints to load/upload
datasets, render live Matplotlib/Seaborn previews, export PNG/SVG/PDF files, and
generate reproducible YAML specs & Python snippets.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import yaml

matplotlib.use("Agg")

from .io import apply_filters, load_data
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
from .spec import PLOT_DISPATCH
from .style import PALETTES, PRESETS, use_style

# Ensure Matplotlib plotting happens safely on one thread at a time
_RENDER_LOCK = threading.Lock()

# Default smart presets when switching between built-in NGS example datasets
EXAMPLE_DEFAULTS: dict[str, dict[str, Any]] = {
    "ngs_yield_comparison.csv": {
        "plot_type": "bar",
        "x": "input_dna",
        "y": "library_yield_ng",
        "hue": "protocol",
        "title": "NGS Library Yield Across DNA Input Amounts",
        "subtitle": "Mean ± SD with individual replicates (n = 5)",
        "xlabel": "DNA Input Mass",
        "ylabel": "Library Yield (ng)",
        "ref_y": 150,
        "ref_y_label": "Min QC Yield (150 ng)",
    },
    "ngs_read_fate_by_protocol.csv": {
        "plot_type": "stacked_bar",
        "x": "protocol",
        "y": "read_pct",
        "hue": "read_category",
        "title": "Sequencing Read Fate Composition Across Protocols",
        "subtitle": "Combined-Opt increases uniquely mapped reads to 84.6%",
        "xlabel": "",
        "ylabel": "Read Composition (%)",
    },
    "ngs_read_fate.csv": {
        "plot_type": "donut",
        "labels": "read_category",
        "values": "reads_millions",
        "center_text": "48.2M\\nTotal Reads",
        "value_unit": "M",
        "title": "Sequencing Read Fate Composition",
        "subtitle": "Combined-Opt protocol (10 ng input, NovaSeq 6000)",
        "preset": "slide_square",
    },
    "ngs_fragment_qc.csv": {
        "plot_type": "violin",
        "x": "protocol",
        "y": "duplication_pct",
        "title": "PCR Duplication Rate Distribution",
        "subtitle": "Combined-Opt reduces duplication rate >2.5× vs. Standard Kit",
        "xlabel": "",
        "ylabel": "PCR Duplication Rate (%)",
        "ref_y": 10,
        "ref_y_label": "QC Max Target (≤ 10%)",
    },
    "ngs_ligation_matrix.csv": {
        "plot_type": "heatmap",
        "index": "ligation_time_min",
        "columns": "adapter_ratio",
        "values": "conversion_pct",
        "cbar_label": "Conversion Efficiency (%)",
        "title": "Adapter Ligation Optimization Matrix",
        "subtitle": "Sweet spot at 20 min ligation and 15:1–20:1 adapter ratio",
        "xlabel": "Adapter : Insert Molar Ratio",
        "ylabel": "Ligation Time",
        "preset": "slide_square",
    },
    "ngs_pcr_titration.csv": {
        "plot_type": "line",
        "x": "pcr_cycles",
        "y": "library_yield_nM",
        "hue": "protocol",
        "title": "PCR Cycle Titration — Molar Yield",
        "subtitle": "Combined-Opt reaches 30 nM target 2 cycles earlier",
        "xlabel": "PCR Cycles",
        "ylabel": "Library Concentration (nM)",
        "ref_y": 30,
        "ref_y_label": "Sequencing Target (30 nM)",
    },
    "ngs_tradeoff_summary.csv": {
        "plot_type": "scatter",
        "x": "library_yield_nM",
        "y": "duplication_pct",
        "hue": "protocol",
        "size": "adapter_dimer_pct",
        "label_col": "run_id",
        "title": "Yield vs. Duplication Trade-off Across Runs",
        "subtitle": "Bubble size encodes adapter dimer % (smaller is cleaner)",
        "xlabel": "Library Molar Yield (nM)",
        "ylabel": "PCR Duplication Rate (%)",
        "preset": "slide_square",
    },
    "ngs_bioanalyzer_traces.csv": {
        "plot_type": "fragment_trace",
        "x": "fragment_size_bp",
        "y": "signal_fu",
        "hue": "protocol",
        "dimer_min": 115,
        "dimer_max": 160,
        "target_min": 260,
        "target_max": 410,
        "title": "Bioanalyzer Fragment Size Traces Across Protocols",
        "subtitle": "Combined-Opt eliminates the ~136 bp adapter dimer peak",
        "xlabel": "Fragment Size (bp)",
        "ylabel": "Fluorescence Intensity (FU)",
    },
    "ngs_gc_bias.csv": {
        "plot_type": "gc_bias",
        "x": "gc_pct",
        "y": "norm_coverage",
        "hue": "protocol",
        "gc_hist_col": "genome_windows_pct",
        "title": "GC Content Coverage Uniformity Across Protocols",
        "subtitle": "Mean ± SD normalized coverage (n = 4) with reference genome GC histogram",
        "xlabel": "GC Content (%)",
        "ylabel": "Normalized Coverage (Relative to Mean)",
    },
}

DEFAULT_NGS_COLOR_MAP: dict[str, str] = {
    "Standard Kit": "#718096",
    "Enz-Frag v1": "#E69F00",
    "Ligation-Opt": "#2B6CB0",
    "Combined-Opt": "#009E73",
    "Uniquely Mapped": "#009E73",
    "PCR Duplicates": "#E69F00",
    "Off-Target": "#2B6CB0",
    "Adapter Dimers": "#D55E00",
    "Unmapped": "#94A3B8",
}


class DatasetStore:
    """Manages built-in example datasets and user-uploaded datasets in memory."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or self._discover_examples_dir()
        self._uploads: dict[str, tuple[str, pd.DataFrame]] = {}

    @staticmethod
    def _discover_examples_dir() -> Path | None:
        candidates = [
            Path.cwd() / "examples" / "data",
            Path(__file__).resolve().parents[2] / "examples" / "data",
        ]
        for c in candidates:
            if c.is_dir():
                return c
        return None

    def list_examples(self) -> list[dict[str, Any]]:
        if not self.data_dir or not self.data_dir.is_dir():
            return []
        files = sorted(
            p for p in self.data_dir.iterdir()
            if p.suffix.lower() in {".csv", ".tsv", ".txt", ".json", ".xlsx", ".xls"}
        )
        return [
            {
                "id": f"example:{p.name}",
                "name": p.name,
                "defaults": EXAMPLE_DEFAULTS.get(p.name, {}),
            }
            for p in files
        ]

    def add_upload(self, filename: str, raw_bytes: bytes) -> tuple[str, pd.DataFrame]:
        suffix = Path(filename).suffix.lower()
        buf = io.BytesIO(raw_bytes)
        if suffix == ".csv":
            df = pd.read_csv(buf)
        elif suffix in (".tsv", ".txt"):
            df = pd.read_csv(buf, sep="\t")
        elif suffix == ".json":
            df = pd.read_json(buf)
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(buf)
        else:
            # Fallback: try CSV parsing
            df = pd.read_csv(io.BytesIO(raw_bytes))

        ds_id = f"upload:{uuid.uuid4().hex[:10]}"
        self._uploads[ds_id] = (filename, df)
        return ds_id, df

    def get(self, dataset_id: str) -> tuple[str, pd.DataFrame]:
        if dataset_id.startswith("upload:"):
            if dataset_id not in self._uploads:
                raise KeyError("Uploaded dataset expired or not found. Please re-upload.")
            return self._uploads[dataset_id]
        if dataset_id.startswith("example:"):
            fname = dataset_id.split("example:", 1)[1]
            if not self.data_dir:
                raise FileNotFoundError("Examples data directory not found.")
            path = (self.data_dir / fname).resolve()
            if path.parent != self.data_dir.resolve() or not path.exists():
                raise FileNotFoundError(f"Example dataset not found: {fname}")
            return fname, load_data(path)
        raise ValueError(f"Invalid dataset id: {dataset_id}")


def describe_dataframe(dataset_id: str, name: str, df: pd.DataFrame) -> dict[str, Any]:
    """Return column metadata, unique categories, and preview rows for the UI."""
    columns = []
    for col in df.columns:
        is_num = bool(pd.api.types.is_numeric_dtype(df[col]))
        uniq = [str(v) for v in pd.unique(df[col].dropna())[:30]]
        columns.append({
            "name": str(col),
            "dtype": "numeric" if is_num else "categorical",
            "n_unique": int(df[col].nunique(dropna=True)),
            "unique_values": uniq,
        })

    preview_df = df.head(15).copy()
    preview_rows = json.loads(preview_df.to_json(orient="records"))
    return {
        "id": dataset_id,
        "name": name,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": columns,
        "preview": preview_rows,
        "defaults": EXAMPLE_DEFAULTS.get(name, {}),
    }


def _clean_opt(val: Any) -> Any:
    if val in ("", None, "none", "__none__"):
        return None
    return val


def _build_plot_kwargs(payload: dict[str, Any], df: pd.DataFrame) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Translate UI JSON payload into `(plot_type, plot_kwargs, style_kwargs)`."""
    plot_type = str(payload.get("plot_type", "bar")).lower()
    if plot_type not in PLOT_DISPATCH:
        raise ValueError(f"Unsupported plot type: {plot_type}")

    preset = str(payload.get("preset", "slide_wide"))
    palette = str(payload.get("palette", "scientific"))
    color_map = payload.get("color_map") or {}
    color_map = {str(k): str(v) for k, v in color_map.items() if v}

    title = payload.get("title") or None
    subtitle = payload.get("subtitle") or None
    xlabel = payload.get("xlabel") if payload.get("xlabel") is not None else None
    ylabel = payload.get("ylabel") if payload.get("ylabel") is not None else None

    # Optional reference line(s)
    reference_lines: list[dict[str, Any]] = []
    ref_y = payload.get("ref_y")
    if ref_y not in (None, ""):
        reference_lines.append({
            "axis": "y",
            "value": float(ref_y),
            "label": str(payload.get("ref_y_label") or f"Target ({ref_y})"),
            "color": str(payload.get("ref_y_color") or "#DC2626"),
        })

    kw: dict[str, Any] = {
        "title": title,
        "subtitle": subtitle,
        "preset": preset,
    }
    if plot_type not in ("heatmap",):
        kw["palette"] = palette
        if color_map:
            kw["color_map"] = color_map

    if plot_type in ("bar", "box", "violin"):
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        hue = _clean_opt(payload.get("hue"))
        if hue and hue != kw["x"]:
            kw["hue"] = hue
        kw["show_points"] = bool(payload.get("show_points", True))
        kw["horizontal"] = bool(payload.get("horizontal", False))
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if payload.get("xtick_rotation"):
            kw["xtick_rotation"] = float(payload["xtick_rotation"])
        if reference_lines:
            kw["reference_lines"] = reference_lines

        if plot_type == "bar":
            kw["estimator"] = payload.get("estimator", "mean")
            kw["errorbar"] = _clean_opt(payload.get("errorbar", "sd"))
            kw["show_values"] = bool(payload.get("show_values", True))
            kw["value_fmt"] = payload.get("value_fmt") or "{:.1f}"
        elif plot_type == "box":
            kw["show_mean"] = bool(payload.get("show_mean", True))
        elif plot_type == "violin":
            kw["inner"] = _clean_opt(payload.get("inner", "box"))

    elif plot_type == "stacked_bar":
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        kw["hue"] = payload["hue"]
        kw["normalize"] = bool(payload.get("normalize", True))
        kw["horizontal"] = bool(payload.get("horizontal", False))
        kw["show_values"] = bool(payload.get("show_values", True))
        kw["min_segment_label"] = float(payload.get("min_segment_label", 5.0))
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if payload.get("xtick_rotation"):
            kw["xtick_rotation"] = float(payload["xtick_rotation"])
        if reference_lines:
            kw["reference_lines"] = reference_lines

    elif plot_type in ("pie", "donut"):
        kw["labels"] = payload["labels"]
        kw["values"] = payload["values"]
        kw["donut"] = plot_type == "donut" or bool(payload.get("donut", True))
        center_txt = payload.get("center_text") or None
        if center_txt:
            kw["center_text"] = str(center_txt).replace("\\n", "\n")
        kw["value_unit"] = str(payload.get("value_unit") or "")
        kw["other_threshold"] = 0.0
        kw["min_pct_label"] = float(payload.get("min_pct_label", 5.5))

    elif plot_type == "heatmap":
        kw["index"] = payload["index"]
        kw["columns"] = payload["columns"]
        kw["values"] = payload["values"]
        kw["cmap"] = payload.get("cmap") or "YlGnBu"
        kw["annot"] = bool(payload.get("annot", True))
        kw["fmt"] = payload.get("fmt") or ".1f"
        kw["square"] = bool(payload.get("square", False))
        if payload.get("cbar_label"):
            kw["cbar_label"] = str(payload["cbar_label"])
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if payload.get("xtick_rotation"):
            kw["xtick_rotation"] = float(payload["xtick_rotation"])

    elif plot_type == "line":
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        hue = _clean_opt(payload.get("hue"))
        if hue:
            kw["hue"] = hue
        kw["estimator"] = payload.get("estimator", "mean")
        kw["errorbar"] = _clean_opt(payload.get("errorbar", "sd"))
        kw["markers"] = bool(payload.get("markers", True))
        kw["show_points"] = bool(payload.get("show_points", False))
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if reference_lines:
            kw["reference_lines"] = reference_lines

    elif plot_type == "scatter":
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        hue = _clean_opt(payload.get("hue"))
        if hue:
            kw["hue"] = hue
        size = _clean_opt(payload.get("size"))
        if size:
            kw["size"] = size
        label_col = _clean_opt(payload.get("label_col"))
        if label_col:
            kw["label_col"] = label_col
        kw["trendline"] = bool(payload.get("trendline", False))
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if reference_lines:
            kw["reference_lines"] = reference_lines

    elif plot_type == "fragment_trace":
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        hue = _clean_opt(payload.get("hue"))
        if hue:
            kw["hue"] = hue
        kw["fill"] = bool(payload.get("fill", True))
        kw["annotate_peaks"] = bool(payload.get("annotate_peaks", True))
        norm = _clean_opt(payload.get("normalize_trace"))
        if norm:
            kw["normalize"] = norm
        d_min, d_max = payload.get("dimer_min"), payload.get("dimer_max")
        if d_min not in (None, "") and d_max not in (None, ""):
            kw["dimer_region"] = {"xmin": float(d_min), "xmax": float(d_max), "label": "Adapter Dimer"}
        t_min, t_max = payload.get("target_min"), payload.get("target_max")
        if t_min not in (None, "") and t_max not in (None, ""):
            kw["target_region"] = {"xmin": float(t_min), "xmax": float(t_max), "label": "Target Library"}
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if reference_lines:
            kw["reference_lines"] = reference_lines

    elif plot_type == "gc_bias":
        kw["x"] = payload["x"]
        kw["y"] = payload["y"]
        hue = _clean_opt(payload.get("hue"))
        if hue:
            kw["hue"] = hue
        hist_col = _clean_opt(payload.get("gc_hist_col"))
        if hist_col and hist_col in df.columns:
            kw["gc_hist_col"] = hist_col
        kw["errorbar"] = _clean_opt(payload.get("errorbar", "sd"))
        kw["ideal_line"] = 1.0
        kw["ideal_band"] = (0.8, 1.2)
        kw["xlabel"] = xlabel
        kw["ylabel"] = ylabel
        if reference_lines:
            kw["reference_lines"] = reference_lines

    style_kw = {"preset": preset, "palette": palette, "color_map": color_map or None}
    return plot_type, kw, style_kw


def _generate_yaml_and_python(
    dataset_name: str,
    plot_type: str,
    plot_kwargs: dict[str, Any],
    style_kwargs: dict[str, Any],
    filters: dict[str, Any] | None,
) -> tuple[str, str]:
    """Generate clean, copy-pasteable YAML spec and Python code matching current UI state."""
    clean_plot = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in plot_kwargs.items()
        if k not in ("preset", "palette", "color_map") and v is not None
    }
    spec_dict: dict[str, Any] = {
        "preset": style_kwargs["preset"],
        "palette": style_kwargs["palette"],
        "data": dataset_name,
    }
    if style_kwargs.get("color_map"):
        spec_dict["color_map"] = style_kwargs["color_map"]
    if filters:
        spec_dict["filters"] = filters
    spec_dict["plot"] = {"type": plot_type, **clean_plot}
    spec_dict["output"] = {
        "path": f"output/{Path(dataset_name).stem}_{plot_type}",
        "formats": ["png", "svg"],
    }
    yaml_str = yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True)

    fn_name = PLOT_DISPATCH[plot_type].__name__
    lines = [
        "import figgen",
        "",
        "figgen.apply_style(",
        f"    preset={style_kwargs['preset']!r},",
        f"    palette={style_kwargs['palette']!r},",
    ]
    if style_kwargs.get("color_map"):
        lines.append(f"    color_map={style_kwargs['color_map']!r},")
    lines.append(")")
    lines.append("")
    if filters:
        lines.append(f"df = figgen.load_data({dataset_name!r}, filters={filters!r})")
    else:
        lines.append(f"df = figgen.load_data({dataset_name!r})")
    lines.append("")
    lines.append(f"fig, ax = figgen.{fn_name}(")
    lines.append("    df,")
    for k, v in clean_plot.items():
        lines.append(f"    {k}={v!r},")
    lines.append(")")
    lines.append(f"figgen.save_figure(fig, 'output/{Path(dataset_name).stem}_{plot_type}', formats=['png', 'svg'], close=True)")
    return yaml_str, "\n".join(lines)


def render_payload_bytes(
    store: DatasetStore,
    payload: dict[str, Any],
    *,
    fmt: str = "png",
    dpi: int | None = None,
) -> tuple[bytes, str, str]:
    """Render a UI figure request into `(file_bytes, yaml_spec, python_code)`."""
    ds_name, df = store.get(str(payload["dataset_id"]))
    filters = payload.get("filters") or None
    if filters:
        df = apply_filters(df, filters)
        if df.empty:
            raise ValueError("Selected filter returned 0 rows.")

    plot_type, plot_kwargs, style_kwargs = _build_plot_kwargs(payload, df)
    yaml_str, py_str = _generate_yaml_and_python(ds_name, plot_type, plot_kwargs, style_kwargs, filters)

    if fmt == "yaml":
        return yaml_str.encode("utf-8"), yaml_str, py_str

    plot_fn = PLOT_DISPATCH[plot_type]
    with _RENDER_LOCK:
        with use_style(**style_kwargs) as p:
            canvas = FigureCanvas(1, 1, preset=p)
            plot_fn(df, ax=canvas.ax(0), **plot_kwargs)
            buf = io.BytesIO()
            export_dpi = dpi if dpi is not None else p.dpi
            canvas.fig.savefig(
                buf,
                format=fmt,
                dpi=export_dpi,
                bbox_inches="tight",
                pad_inches=0.14 if p.category == "presentation" else 0.06,
                facecolor="#FFFFFF",
            )
            plt.close(canvas.fig)
            return buf.getvalue(), yaml_str, py_str


def _static_index_html() -> bytes:
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return html_path.read_bytes()


def create_server(
    host: str = "127.0.0.1",
    port: int = 8501,
    data_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for figgen Studio."""
    store = DatasetStore(data_dir=data_dir)

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep terminal output concise
            pass

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(_static_index_html(), "text/html; charset=utf-8")
                    return

                if parsed.path == "/api/meta":
                    presets_meta = [
                        {
                            "name": name,
                            "category": p.category,
                            "description": p.description,
                            "figsize": list(p.figsize),
                            "dpi": p.dpi,
                        }
                        for name, p in PRESETS.items()
                    ]
                    self._send_json({
                        "presets": presets_meta,
                        "palettes": PALETTES,
                        "default_color_map": DEFAULT_NGS_COLOR_MAP,
                        "examples": store.list_examples(),
                    })
                    return

                if parsed.path == "/api/dataset":
                    qs = parse_qs(parsed.query)
                    ds_id = qs.get("id", [""])[0]
                    name, df = store.get(ds_id)
                    self._send_json(describe_dataframe(ds_id, name, df))
                    return

                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/upload":
                    body = self._read_json_body()
                    filename = str(body.get("filename", "uploaded.csv"))
                    content_b64 = str(body["content_base64"])
                    raw_bytes = base64.b64decode(content_b64)
                    ds_id, df = store.add_upload(filename, raw_bytes)
                    self._send_json(describe_dataframe(ds_id, filename, df))
                    return

                if parsed.path == "/api/render":
                    payload = self._read_json_body()
                    png_bytes, yaml_str, py_str = render_payload_bytes(store, payload, fmt="png", dpi=150)
                    self._send_json({
                        "image_base64": base64.b64encode(png_bytes).decode("ascii"),
                        "yaml": yaml_str,
                        "python": py_str,
                    })
                    return

                if parsed.path == "/api/export":
                    payload = self._read_json_body()
                    fmt = str(payload.get("format", "png")).lower()
                    if fmt not in ("png", "svg", "pdf", "yaml"):
                        raise ValueError(f"Unsupported export format: {fmt}")
                    raw_bytes, _, _ = render_payload_bytes(store, payload, fmt=fmt)
                    mime = {
                        "png": "image/png",
                        "svg": "image/svg+xml",
                        "pdf": "application/pdf",
                        "yaml": "text/yaml; charset=utf-8",
                    }[fmt]
                    stem = f"figgen_{payload.get('plot_type', 'figure')}"
                    self._send_bytes(raw_bytes, mime, filename=f"{stem}.{fmt}")
                    return

                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json(
                    {"error": str(exc), "detail": traceback.format_exc().splitlines()[-1]},
                    status=400,
                )

    return ThreadingHTTPServer((host, port), StudioHandler)


def launch_ui(
    host: str = "127.0.0.1",
    port: int = 8501,
    *,
    open_browser: bool = True,
    data_dir: Path | None = None,
) -> None:
    """Start the local figgen Studio web UI and optionally open a browser tab."""
    server = create_server(host=host, port=port, data_dir=data_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"figgen Studio running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped figgen Studio.")
    finally:
        server.server_close()
