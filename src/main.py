from __future__ import annotations
import argparse
from pathlib import Path
import json, sys

def _apply_config_to_argv():
    """
    If --config is provided, or if config.json exists in CWD,
    read JSON and append --key value pairs to sys.argv for argparse.
    """
    config_path = None
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        if i + 1 >= len(sys.argv):
            raise SystemExit("ERROR: --config given without a path")
        config_path = sys.argv[i + 1]
 
        del sys.argv[i:i+2]
    elif Path("config.json").exists():
        config_path = "config.json"

    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            if v is None:
                continue
            sys.argv.extend([f"--{k}", str(v)])

_apply_config_to_argv()



from anomaly.io import load_dataset
from anomaly.split import select_normal_window
from anomaly.pca_detector import PCABasedDetector
from anomaly.scoring import map_scores_to_percentile_0_100
from anomaly.writer import append_outputs_and_save


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Multivariate time-series anomaly detection (PCA reconstruction error) "
            "that appends Abnormality_score and top_feature_1..7 to the CSV."
        )
    )
    p.add_argument("--input_csv", required=True, type=Path)
    p.add_argument("--output_csv", required=True, type=Path)
    p.add_argument("--timestamp_col", default="Time", type=str)
    p.add_argument("--normal_start", required=True, type=str, help="e.g. 2004-01-01 00:00")
    p.add_argument("--normal_end", required=True, type=str, help="e.g. 2004-01-05 23:59")
    p.add_argument("--n_components", type=float, default=0.95, help="PCA n_components or variance ratio (default 0.95)")
    p.add_argument("--max_top_features", type=int, default=7)
    p.add_argument("--min_contrib_percent", type=float, default=1.0, help="Only list features contributing > this percent")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--topN", type=int, default=50, help="How many top anomalies to export to a short report")
    return p


def main():
    args = build_arg_parser().parse_args()

    df, feature_cols, ts = load_dataset(
        csv_path=args.input_csv,
        timestamp_col=args.timestamp_col,
    )

    train_idx = select_normal_window(ts, args.normal_start, args.normal_end)
    if train_idx.sum() < 10:
        raise ValueError("Normal training window too small; check --normal_start/--normal_end")

    detector = PCABasedDetector(
        n_components=args.n_components,
        random_state=args.seed,
    )
    detector.fit(df.loc[train_idx, feature_cols])

    scores, contrib_lists = detector.score_with_contributors(
        df[feature_cols], feature_cols, max_top=args.max_top_features, min_percent=args.min_contrib_percent
    )

    abnormality_0_100 = map_scores_to_percentile_0_100(scores)

    out_df = append_outputs_and_save(
        original=df,
        abnormality=abnormality_0_100,
        contributors=contrib_lists,
        output_csv=args.output_csv,
    )

    report_cols = ["Time", "Abnormality_score"] + [f"top_feature_{i}" for i in range(1, 8)]
    top_anomalies = out_df.nlargest(args.topN, "Abnormality_score")[report_cols]
    report_path = Path(args.output_csv).with_name(f"top{args.topN}_anomalies.csv")
    top_anomalies.to_csv(report_path, index=False)
    print(f"Saved top {args.topN} anomalies report to: {report_path}")

    print("Saved:", args.output_csv)
    print("Rows, Cols:", out_df.shape)
    print(
        "Abnormality_score range:",
        (float(out_df["Abnormality_score"].min()), float(out_df["Abnormality_score"].max())),
    )


if __name__ == "__main__":
    main()
