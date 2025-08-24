from __future__ import annotations
import pandas as pd


def select_normal_window(ts: pd.Series, start: str, end: str) -> pd.Series:
    """Return a boolean mask for timestamps within [start, end]."""
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts > end_ts:
        raise ValueError("normal_start must be <= normal_end")
    mask = (ts >= start_ts) & (ts <= end_ts)
    return mask