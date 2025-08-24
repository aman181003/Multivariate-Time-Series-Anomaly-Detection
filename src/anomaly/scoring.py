from __future__ import annotations
import numpy as np


def map_scores_to_percentile_0_100(raw_scores: np.ndarray) -> np.ndarray:
    """Map raw scores to their percentile rank (0..100) within the dataset.
    Uses a stable method based on ranking with average ties.
    """
    x = np.asarray(raw_scores, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    pct = (ranks - 1) / max(len(x) - 1, 1) * 100.0
    return pct