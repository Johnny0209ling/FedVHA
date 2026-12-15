"""Summarize externally supplied server profiling CSVs without warm-up rows."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.input_dir.rglob("server_profile_*.csv"))
    if not paths:
        parser.error("No server profiling CSVs found")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new, empty output directory")
    summaries = []
    for path in paths:
        frame = pd.read_csv(path)
        phases = [
            f"server_{p}_time_seconds" for p in ("prepare", "post_client", "aggregate")
        ]
        if not (
            (frame[phases].sum(axis=1) - frame.server_total_time_seconds).abs() < 1e-8
        ).all():
            raise ValueError(f"Phase totals disagree: {path}")
        if frame["round"].duplicated().any():
            raise ValueError(f"Duplicate rounds: {path}")
        effective = frame[~frame.is_warmup.astype(str).str.lower().eq("true")]
        if effective.empty:
            raise ValueError(f"No post-warm-up rounds: {path}")
        row = {
            "file": str(path),
            "method": frame.method.iloc[0],
            "effective_rounds": len(effective),
        }
        for column in frame.columns:
            if column.startswith("server_"):
                row[column + "_mean"] = effective[column].mean()
                row[column + "_std"] = (
                    effective[column].std(ddof=1) if len(effective) > 1 else 0.0
                )
        summaries.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summaries)
    table.to_csv(args.output_dir / "profile_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(
        axes,
        ["server_total_time_seconds", "server_peak_allocated_mb"],
        ["Server Time (s/round)", "Server Peak Allocated (MiB)"],
    ):
        ax.bar(
            table.method,
            table[metric + "_mean"],
            yerr=table[metric + "_std"],
            capsize=3,
            color="#4ECDC4",
        )
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(args.output_dir / "server_profile.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
