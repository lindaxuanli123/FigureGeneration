"""Data loading (CSV, TSV, JSON, Excel), declarative filtering, and YAML spec parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"YAML file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping at root of {file_path}.")
    return loaded


def apply_filters(df: pd.DataFrame, filters: Mapping[str, Any] | None) -> pd.DataFrame:
    """Filter a DataFrame using simple equality or list-membership rules.

    Example:
        filters = {"input_ng": 10, "protocol": ["Control", "Protocol A", "Protocol B"]}
    """
    if not filters:
        return df
    out = df.copy()
    for col, cond in filters.items():
        if col not in out.columns:
            raise KeyError(f"Filter column '{col}' not found in data columns: {list(out.columns)}")
        if isinstance(cond, (list, tuple, set)):
            out = out[out[col].isin(cond)]
        else:
            out = out[out[col] == cond]
    return out.reset_index(drop=True)


def load_data(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    sheet_name: str | int | None = 0,
    filters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Load tabular experiment results from CSV, TSV, JSON, or Excel."""
    raw_path = Path(path)
    if not raw_path.is_absolute() and base_dir is not None:
        file_path = (Path(base_dir) / raw_path).resolve()
    else:
        file_path = raw_path.resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in (".tsv", ".txt"):
        df = pd.read_csv(file_path, sep="\t")
    elif suffix == ".json":
        df = pd.read_json(file_path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, sheet_name=sheet_name if sheet_name is not None else 0)
    else:
        raise ValueError(
            f"Unsupported data format '{suffix}' for {file_path}. "
            "Supported formats: .csv, .tsv, .txt, .json, .xlsx, .xls"
        )

    return apply_filters(df, filters)
