from __future__ import annotations
from pathlib import Path
from typing import List, Tuple


import pandas as pd
import numpy as np




def load_dataset(csv_path: Path, timestamp_col: str = "Time") -> Tuple[pd.DataFrame, List[str], pd.Series]:
    """Read CSV, parse timestamp, sort, and return (df, feature_cols, timestamp_series).
    - Drops rows with entirely missing features (not expected here).
    - Excludes `timestamp_col` from features.
    """
    df = pd.read_csv(csv_path)


    if timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col '{timestamp_col}' not found in CSV columns")


    ts = pd.to_datetime(df[timestamp_col], errors="coerce")
    if ts.isna().any():
        raise ValueError("Failed to parse some timestamps; please check the Time column format.")


    order = np.argsort(ts.values)
    df = df.iloc[order].reset_index(drop=True)
    ts = ts.iloc[order].reset_index(drop=True)


    feature_cols = [c for c in df.columns if c != timestamp_col and pd.api.types.is_numeric_dtype(df[c])]


    if df[feature_cols].isna().any().any():
        df[feature_cols] = df[feature_cols].ffill().bfill().interpolate(limit_direction="both")


    nunique = df[feature_cols].nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        df = df.drop(columns=const_cols)
        feature_cols = [c for c in feature_cols if c not in const_cols]


    return df, feature_cols, ts