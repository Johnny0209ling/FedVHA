"""Validate training logs, summarize raw metrics, and draw paper-style curves.

Run from the repository root with ``python -m analysis.analyze_experiments``.
External baseline logs are supported, but baseline implementations are not included.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = [
    "fedavg",
    "fedprox",
    "fedawa",
    "fedadam",
    "fednova",
    "moon",
    "feddf",
    "fedvha",
]
LABELS = dict(
    zip(
        METHODS,
        [
            "FedAvg",
            "FedProx",
            "FedAWA",
            "FedAdam",
            "FedNova",
            "MOON",
            "FedDF",
            "FedVHA",
        ],
    )
)
PALETTES = {
    0.1: [
        "#F59191",
        "#A9C1DD",
        "#C5ABF2",
        "#9FD1C8",
        "#B7D99A",
        "#E8A6CB",
        "#D9B66F",
        "#4ECDC4",
    ],
    0.5: [
        "#F4B289",
        "#5C93CB",
        "#A379C5",
        "#76B7B2",
        "#86BC6C",
        "#C986B6",
        "#C69C4E",
        "#95E1D3",
    ],
    1.0: [
        "#F7C988",
        "#488BCA",
        "#836091",
        "#5CA89F",
        "#59A14F",
        "#B07AA1",
        "#A87C2A",
        "#78DEC7",
    ],
}
GROUP = [
    "dataset",
    "model",
    "beta",
    "server_val_ratio",
    "server_val_per_class",
    "server_val_distribution",
    "server_val_alpha",
    "ablation",
]
METRICS = ["final_accuracy", "best_accuracy", "accuracy_auc"]
NUMBER = r"[-+0-9.eE]+"


def field(text, key, default=None):
    """Read an exact key from logger output, avoiding suffix collisions."""
    match = re.search(r"(?<![\w])" + re.escape(key) + r"=([^\s]+)", text)
    return match.group(1) if match else default


def parse_log(path, expected_rounds=300):
    """Reject missing/duplicate rounds instead of silently interpolating them."""
    text = Path(path).read_text(encoding="utf-8-sig")
    method = field(text, "algorithm")
    if method == "hyperfedavg":  # Historical input only; new runs use fedvha.
        method = "fedvha"
    metadata = {
        "method": method,
        "dataset": field(text, "dataset"),
        "model": field(text, "model"),
        "seed": int(field(text, "seed", "-1")),
        "beta": float(field(text, "beta", "nan")),
        "server_val_ratio": float(field(text, "server_val_ratio", "0")),
        "server_val_per_class": int(field(text, "server_val_per_class", "200")),
        "server_val_distribution": field(text, "server_val_distribution", "balanced"),
        "server_val_alpha": float(field(text, "server_val_alpha", "1")),
        "ablation": field(text, "ablation", field(text, "hn_ablation", "full")),
    }
    if (
        not all(metadata[k] for k in ("method", "dataset", "model"))
        or metadata["seed"] < 0
        or not np.isfinite(metadata["beta"])
    ):
        raise ValueError(f"Missing run identity in {path}")
    rows = []
    for line in text.splitlines():
        r = re.search(r"\bround=(\d+)\s+selected=", line)
        a = re.search(r"\btest_acc=(" + NUMBER + r")", line)
        if r and a:
            rows.append((int(r.group(1)), float(a.group(1))))
    if [r for r, _ in rows] != list(range(1, expected_rounds + 1)):
        raise ValueError(
            f"Expected unique contiguous rounds 1..{expected_rounds}: {path}"
        )
    if int(field(text, "test_interval", "1")) != 1:
        raise ValueError(f"Per-round evaluation is required for accuracy AUC: {path}")
    values = np.asarray([a for _, a in rows])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Invalid accuracy values in {path}")
    return metadata, values


def summarize(values):
    """Compute unsmoothed final, best, and discrete normalized accuracy AUC."""
    return dict(
        zip(METRICS, [float(values[-1]), float(values.max()), float(values.mean())])
    )


def write_analysis(
    paths, output, expected_rounds=300, expected_seeds=(2020, 2021, 2022), window=30
):
    """Write a total table and one PNG per dataset/beta/protocol combination."""
    runs, curves, identities = [], [], set()
    for path in paths:
        meta, values = parse_log(path, expected_rounds)
        identity = tuple(meta[k] for k in GROUP + ["method", "seed"])
        if identity in identities:
            raise ValueError(f"Duplicate run identity: {path}")
        identities.add(identity)
        runs.append({**meta, **summarize(values), "log_path": str(path)})
        curves.extend(
            {**meta, "round": i + 1, "accuracy": value}
            for i, value in enumerate(values)
        )
    if not runs:
        raise ValueError("No training.log files found")
    frame, curve_frame = pd.DataFrame(runs), pd.DataFrame(curves)
    for key, group in frame.groupby(GROUP + ["method"], dropna=False):
        if set(group.seed) != set(expected_seeds):
            raise ValueError(f"Unexpected seeds for {key}: {sorted(group.seed)}")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new, empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for key, group in frame.groupby(GROUP + ["method"], sort=False):
        row = dict(zip(GROUP + ["method"], key))
        row["method"] = LABELS.get(row["method"], row["method"])
        row["seeds"] = ";".join(map(str, sorted(group.seed)))
        for metric in METRICS:
            values = group[metric].to_numpy() * 100
            row[metric + "_mean"] = values.mean()
            row[metric + "_std"] = values.std(ddof=1) if len(values) > 1 else 0.0
            row[metric] = f"{row[metric + '_mean']:.2f} +/- {row[metric + '_std']:.2f}"
        table.append(row)
    pd.DataFrame(table).to_csv(output / "all_metrics.csv", index=False)
    for key, group in curve_frame.groupby(GROUP, sort=True):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        palette = dict(zip(METHODS, PALETTES.get(float(key[2]), PALETTES[0.1])))
        present = set(group.method)
        for method in METHODS + sorted(present - set(METHODS)):
            part = group[group.method == method]
            if part.empty:
                continue
            values = part.groupby("round").accuracy.mean().to_numpy()
            width = min(window, len(values))
            # Match the original notebook: temporal rolling SD, not seed SD.
            mean = np.convolve(values, np.ones(width) / width, mode="valid")
            std = np.array(
                [values[i : i + width].std(ddof=0) for i in range(len(mean))]
            )
            x = np.arange(width, len(values) + 1)
            (line,) = ax.plot(
                x,
                mean,
                label=LABELS.get(method, method),
                color=palette.get(method),
                linewidth=2.2,
            )
            ax.fill_between(
                x, mean - std, mean + std, color=line.get_color(), alpha=0.16
            )
        ax.set(
            xlabel="Communication Round",
            ylabel="Test Accuracy",
            title=f"{key[0].upper()} + {key[1]} (beta={key[2]:g})",
        )
        ax.grid(linestyle="--", alpha=0.25)
        ax.legend(ncol=2)
        fig.tight_layout()
        name = "_".join(re.sub(r"[^A-Za-z0-9_.=-]", "-", str(v)) for v in key)
        fig.savefig(output / f"{name}_curve.png", dpi=500)
        plt.close(fig)
    print(f"Validated {len(frame)} runs; wrote {len(table)} table rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-rounds", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2020, 2021, 2022])
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()
    if args.window < 1 or args.expected_rounds < 1:
        parser.error("Window and expected rounds must be positive")
    write_analysis(
        sorted(args.log_root.rglob("training.log")),
        args.output_dir,
        args.expected_rounds,
        args.seeds,
        args.window,
    )


if __name__ == "__main__":
    main()
