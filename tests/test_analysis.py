"""Metric and input-validation tests using disposable synthetic log files."""

import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis.analyze_experiments import parse_log, summarize, write_analysis
from analysis.analyze_profiles import main as profile_main


def log_text(method="fedvha", seed=2020):
    return (
        f"algorithm={method} dataset=cifar10 model=VGG16\n"
        f"rounds=3 beta=0.1 seed={seed}\n"
        "server_val_ratio=0 server_val_per_class=200 server_val_distribution=balanced server_val_alpha=1\n"
        "round=1 selected=[0, 1] test_acc=0.2\n"
        "round=2 selected=[0, 1] test_acc=0.5\n"
        "round=3 selected=[0, 1] test_acc=0.4\n"
    )


class AnalysisTests(unittest.TestCase):
    def test_profile_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "round": i,
                        "method": "fedvha",
                        "is_warmup": i == 1,
                        "server_prepare_time_seconds": 0.1,
                        "server_post_client_time_seconds": 0.2,
                        "server_aggregate_time_seconds": 0.3,
                        "server_total_time_seconds": 0.6,
                        "server_peak_allocated_mb": 0.0,
                    }
                    for i in (1, 2)
                ]
            ).to_csv(root / "server_profile_synthetic.csv", index=False)
            out = root / "summary"
            with patch.object(
                sys,
                "argv",
                [
                    "analyze_profiles",
                    "--input-dir",
                    str(root),
                    "--output-dir",
                    str(out),
                ],
            ):
                profile_main()
            table = pd.read_csv(out / "profile_summary.csv")
            self.assertEqual(table.effective_rounds.iloc[0], 1)
            self.assertEqual(table.server_total_time_seconds_std.iloc[0], 0)
            self.assertTrue((out / "server_profile.png").exists())

    def test_raw_metrics(self):
        metrics = summarize(np.array([0.2, 0.5, 0.4]))
        self.assertEqual(metrics["final_accuracy"], 0.4)
        self.assertEqual(metrics["best_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["accuracy_auc"], 1.1 / 3)

    def test_rounds_and_historical_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.log"
            path.write_text(log_text("hyperfedavg"), encoding="utf-8")
            self.assertEqual(parse_log(path, 3)[0]["method"], "fedvha")
            path.write_text(
                log_text().replace("round=2 selected", "round=1 selected"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                parse_log(path, 3)

    def test_table_curve_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for seed in (2020, 2021, 2022):
                path = root / f"{seed}.log"
                path.write_text(log_text(seed=seed), encoding="utf-8")
                paths.append(path)
            out = root / "analysis"
            write_analysis(paths, out, 3, window=2)
            self.assertEqual(len(list(out.glob("*.png"))), 1)
            self.assertTrue((out / "all_metrics.csv").exists())
            with self.assertRaises(FileExistsError):
                write_analysis(paths, out, 3, window=2)
            with self.assertRaises(ValueError):
                write_analysis(paths[:2], root / "missing_seed", 3, window=2)


if __name__ == "__main__":
    unittest.main()
