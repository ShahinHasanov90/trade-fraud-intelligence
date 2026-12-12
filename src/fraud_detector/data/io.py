"""Read/write declaration frames from Parquet or CSV by file extension."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["load_frame", "save_frame"]


def load_frame(path: str | Path) -> pd.DataFrame:
    """Load a DataFrame from ``.parquet`` or ``.csv``."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, dtype={"hs_code": str})
    raise ValueError(f"Unsupported file type {suffix!r} for {path}; use .parquet or .csv")


def save_frame(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to ``.parquet`` or ``.csv`` (parent dirs created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported file type {suffix!r} for {path}; use .parquet or .csv")
    return path
