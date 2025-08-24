from __future__ import annotations
import sys, json
from pathlib import Path
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from anomaly.split import select_normal_window
from anomaly.pca_detector import PCABasedDetector


def load_config() -> dict:
    cfg_path = None
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        if i + 1 >= len(sys.argv):
            raise SystemExit("ERROR: --config given without a path")
        cfg_path = sys.argv[i + 1]
        del sys.argv[i:i+2]
    elif Path("config.json").exists():
        cfg_path = "config.json"
    else:
        raise SystemExit("No config file. Provide --config <path> or place config.json in CWD.")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def ensure_outdir() -> Path:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M")
    out = Path("reports") / f"plots_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def compute_topN(df: pd.DataFrame, N: int = 50) -> pd.DataFrame:
    return df.nlargest(N, "Abnormality_score").copy()


# ------------------------
# Plots
# ------------------------
def plot_timeseries(df: pd.DataFrame, ts_col: str, outdir: Path,
                    normal_start: str, normal_end: str, top_df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    t = pd.to_datetime(df[ts_col])
    y = df["Abnormality_score"]
    p90 = np.percentile(y, 90)

    plt.plot(t, y, label="Abnormality Score")
    plt.axhline(p90, linestyle="--", label="90th percentile")

    ns, ne = pd.to_datetime(normal_start), pd.to_datetime(normal_end)
    plt.axvspan(ns, ne, color="lightgray", alpha=0.4, label="Training window")

    # Mark top anomalies (first 10)
    t_top = pd.to_datetime(top_df[ts_col].iloc[:10])
    y_top = top_df["Abnormality_score"].iloc[:10]
    plt.scatter(t_top, y_top, marker="o", label="Top anomalies")

    plt.title("Abnormality Score over Time")
    plt.xlabel("Time"); plt.ylabel("Score (0–100)")
    plt.legend()
    plt.tight_layout()
    path = outdir / "01_timeseries.png"
    plt.savefig(path, dpi=160)
    plt.close()


def plot_top10_table(top_df: pd.DataFrame, ts_col: str, outdir: Path):
    cols = [ts_col, "Abnormality_score", "top_feature_1", "top_feature_2", "top_feature_3"]
    tbl = top_df[cols].head(10).copy()
    tbl[ts_col] = pd.to_datetime(tbl[ts_col]).dt.strftime("%Y-%m-%d %H:%M")

    fig, ax = plt.subplots(figsize=(12, 2 + 0.35*len(tbl)))
    ax.axis("off")
    table = ax.table(cellText=tbl.values, colLabels=tbl.columns,
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.2)
    ax.set_title("Top 10 Anomalies (time, score, top causes)", pad=10)
    plt.tight_layout()
    path = outdir / "03_top10_table.png"
    plt.savefig(path, dpi=160)
    plt.close()


def plot_contrib_for_worst(df: pd.DataFrame, ts_col: str, outdir: Path,
                           raw_csv_path: Path, timestamp_col: str,
                           normal_start: str, normal_end: str,
                           n_components: float):
    # Identify worst row
    row = df.nlargest(1, "Abnormality_score").iloc[0]
    center_time = pd.to_datetime(row[ts_col])

    # Load raw CSV
    raw = pd.read_csv(raw_csv_path)
    raw[ts_col] = pd.to_datetime(raw[timestamp_col], errors="coerce")
    raw = raw.sort_values(ts_col).reset_index(drop=True)

    # Numeric features
    feat_cols = [c for c in raw.columns if c != timestamp_col and pd.api.types.is_numeric_dtype(raw[c])]

    # Train PCA on normal window
    ts = pd.to_datetime(raw[timestamp_col])
    train_mask = select_normal_window(ts, normal_start, normal_end)
    det = PCABasedDetector(n_components=n_components, random_state=7)
    det.fit(raw.loc[train_mask, feat_cols])

    # Contributions for worst row
    S, r = det.score(raw[feat_cols])
    idx = int((ts - center_time).abs().argmin())
    per = (r[idx] / max(S[idx], 1e-12)) * 100.0

    s = pd.Series(per, index=feat_cols).sort_values(ascending=False)[:10]
    plt.figure(figsize=(10, 5))
    plt.barh(s.index[::-1], s.values[::-1])
    plt.title(f"Feature contribution (%) at worst anomaly: {center_time}")
    plt.xlabel("Contribution (%)")
    plt.tight_layout()
    path = outdir / "05_contrib_worst_anomaly.png"
    plt.savefig(path, dpi=160)
    plt.close()


# ------------------------
# Main
# ------------------------
def main():
    cfg = load_config()
    scored_csv = Path(cfg["output_csv"])
    raw_csv = Path(cfg["input_csv"])
    ts_col = cfg.get("timestamp_col", "Time")
    normal_start = cfg["normal_start"]
    normal_end   = cfg["normal_end"]
    n_components = float(cfg.get("n_components", 0.95))
    topN = int(cfg.get("topN", 50))

    df = pd.read_csv(scored_csv)
    if ts_col not in df.columns:
        raise SystemExit(f"Timestamp column '{ts_col}' not found in scored CSV.")

    out = ensure_outdir()
    top_df = compute_topN(df, topN)
    print(f"Saving plots to: {out}")

    plot_timeseries(df, ts_col, out, normal_start, normal_end, top_df)
    plot_top10_table(top_df, ts_col, out)
    plot_contrib_for_worst(df, ts_col, out, raw_csv, ts_col,
                           normal_start, normal_end, n_components)

    print("Generated plots: timeseries, top10 table, contribution bar.")


if __name__ == "__main__":
    main()
