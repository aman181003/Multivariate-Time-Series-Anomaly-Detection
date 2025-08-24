from __future__ import annotations
from typing import List


import pandas as pd




def append_outputs_and_save(
    original: pd.DataFrame,
    abnormality,
    contributors: List[List[str]],
    output_csv,
) -> pd.DataFrame:
    out = original.copy()
    out["Abnormality_score"] = abnormality


    for k in range(7):
        col = f"top_feature_{k+1}"
        out[col] = [row[k] if len(row) > k else "" for row in contributors]


    out.to_csv(output_csv, index=False)
    return out