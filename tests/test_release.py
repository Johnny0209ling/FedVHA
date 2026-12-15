"""Synthetic release checks; never download datasets or run paper training."""

import csv
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from args import args_parser
from get_data import (
    FederatedData,
    build_dirichlet_partition,
    compute_client_class_counts,
    compute_client_features,
    make_loader,
    split_server_validation,
)
from hypernetwork import AggregationHyperNetwork
from model import build_model
from server import FedVHA


def configuration(output, profile=False, variant="full"):
    argv = [
        "main.py",
        "--algorithm",
        "fedvha",
        "--dataset",
        "mnist",
        "--model",
        "LeNet",
        "--device",
        "cpu",
        "--K",
        "2",
        "--C",
        "1",
        "--E",
        "1",
        "--r",
        "2",
        "--B",
        "5",
        "--val_batch_size",
        "5",
        "--log_dir",
        str(output),
        "--checkpoint_interval",
        "0",
        "--profile_warmup_rounds",
        "1",
        "--hn_ablation",
        variant,
    ]
    if profile:
        argv.append("--profile_server")
    with patch.object(sys, "argv", argv):
        return args_parser()


def synthetic_data(args):
    """Use private RNGs so test data does not alter model-initialization RNGs."""
    generator = torch.Generator().manual_seed(42)
    dataset = TensorDataset(
        torch.randn(40, 4, generator=generator), torch.arange(40) % 10
    )
    labels = np.arange(20) % 10
    indices = {0: list(range(10)), 1: list(range(10, 20))}
    train = [
        make_loader(
            torch.utils.data.Subset(dataset, ids), args.B, True, args.seed + i, args
        )
        for i, ids in indices.items()
    ]
    reference = torch.utils.data.Subset(dataset, list(range(20, 30)))
    test = torch.utils.data.Subset(dataset, list(range(30, 40)))
    return FederatedData(
        train,
        make_loader(reference, 5, True, args.seed + 10000, args),
        make_loader(reference, 5, False, args.seed + 20000, args),
        make_loader(test, 10, False, args.seed + 30000, args),
        compute_client_features(indices, labels),
        compute_client_class_counts(indices, labels),
        10,
        [10, 10],
        indices,
        list(range(20, 30)),
        [1] * 10,
    )


def tiny_model(*_):
    return torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.BatchNorm1d(8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 10),
    )


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def run_synthetic(self, root, profile=False, variant="full"):
        args = configuration(root, profile, variant)
        with patch("server.build_federated_mnist", synthetic_data), patch(
            "server.build_model", tiny_model
        ), patch("server.tqdm", lambda iterable, **_: iterable):
            trainer = FedVHA(args)
            initial = (
                {k: v.clone() for k, v in trainer.hypernetwork.state_dict().items()}
                if trainer.hypernetwork
                else None
            )
            trainer.server()
        for handler in list(trainer.logger.handlers):
            handler.close()
            trainer.logger.removeHandler(handler)
        return trainer, initial

    def test_profile_switch_preserves_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch(
                "torch.cuda.synchronize",
                side_effect=AssertionError("Unexpected CUDA synchronization"),
            ):
                plain, initial = self.run_synthetic(Path(tmp) / "plain")
                profiled, _ = self.run_synthetic(Path(tmp) / "profiled", profile=True)
            for name, value in plain.model.state_dict().items():
                self.assertTrue(
                    torch.equal(value, profiled.model.state_dict()[name]), name
                )
            self.assertTrue(
                any(
                    not torch.equal(v, plain.hypernetwork.state_dict()[k])
                    for k, v in initial.items()
                )
            )
            self.assertEqual(list((Path(tmp) / "plain").rglob("*.csv")), [])
            files = list((Path(tmp) / "profiled").rglob("*.csv"))
            self.assertEqual(len(files), 1)
            with files[0].open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["is_warmup"] for r in rows], ["True", "False"])
            for row in rows:
                parts = sum(
                    float(row[f"server_{stage}_time_seconds"])
                    for stage in ("prepare", "post_client", "aggregate")
                )
                self.assertAlmostEqual(parts, float(row["server_total_time_seconds"]))
                self.assertEqual(float(row["server_peak_allocated_mb"]), 0)
                self.assertEqual(len(row["selected_clients"].split(";")), 2)

    def test_all_ablation_variants(self):
        for variant in (
            "no_dynamic",
            "no_static",
            "no_regularization",
            "no_validation_feedback",
            "client_embedding",
            "client_scalar",
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                trainer, _ = self.run_synthetic(tmp, variant=variant)
                self.assertTrue(
                    all(
                        torch.isfinite(v).all()
                        for v in trainer.model.state_dict().values()
                    )
                )
                if variant == "no_validation_feedback":
                    self.assertIsNone(trainer.hn_optimizer)
                    self.assertTrue(trainer.client_val_ema)

    def test_memory_peaks_are_maxima(self):
        trainer = FedVHA.__new__(FedVHA)
        trainer.args = SimpleNamespace(
            profile_server=True,
            device=torch.device("cuda:0"),
            profile_warmup_rounds=0,
            algorithm="fedvha",
        )
        trainer._active_profile_row = trainer._new_profile_row(1, [0, 1])
        trainer.args.profile_warmup_rounds = 0
        with patch.object(trainer, "_profile_cuda_enabled", return_value=True), patch(
            "torch.cuda.synchronize"
        ), patch(
            "torch.cuda.max_memory_allocated", side_effect=[20 * 1024**2, 30 * 1024**2]
        ), patch(
            "torch.cuda.max_memory_reserved", side_effect=[40 * 1024**2, 50 * 1024**2]
        ):
            trainer._profile_phase_stop(
                "prepare", {"start": 0, "allocated_start": 10 * 1024**2}
            )
            trainer._profile_phase_stop(
                "aggregate", {"start": 0, "allocated_start": 25 * 1024**2}
            )
        row = trainer._active_profile_row
        self.assertEqual(row["server_peak_allocated_mb"], 30)
        self.assertEqual(row["server_peak_reserved_mb"], 50)
        self.assertEqual(row["server_incremental_peak_allocated_mb"], 10)


class DataTests(unittest.TestCase):
    def test_documented_commands_parse(self):
        commands = 0
        for path in (Path(__file__).resolve().parents[1] / "experiments").glob("*.md"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("nohup python -u main.py "):
                    tokens = shlex.split(line)
                    with patch.object(
                        sys, "argv", ["main.py"] + tokens[4 : tokens.index(">")]
                    ):
                        self.assertEqual(args_parser().algorithm, "fedvha")
                    commands += 1
        self.assertGreaterEqual(commands, 27)

    def test_public_algorithm_and_reference_requirements(self):
        import contextlib
        import io

        for arguments in (
            ["--algorithm", "hyperfedavg"],
            ["--server_val_per_class", "0", "--server_val_ratio", "0"],
        ):
            with self.subTest(arguments=arguments), patch.object(
                sys, "argv", ["main.py"] + arguments
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                    SystemExit
                ):
                    args_parser()

    def test_disjoint_split_and_partition(self):
        labels = np.repeat(np.arange(10), 100)
        pool, reference, counts = split_server_validation(
            labels, 2, np.random.default_rng(1)
        )
        self.assertEqual(counts, [2] * 10)
        self.assertFalse(set(pool) & set(reference))
        partition = build_dirichlet_partition(
            labels, pool, 5, 0.5, 10, np.random.default_rng(2)
        )
        flat = [i for ids in partition.values() for i in ids]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(pool))
        self.assertTrue(all(len(ids) >= 10 for ids in partition.values()))

    def test_ratio_and_shift_counts(self):
        labels = np.repeat(np.arange(10), 100)
        for distribution in ("balanced", "dirichlet"):
            _, reference, counts = split_server_validation(
                labels,
                2,
                np.random.default_rng(3),
                server_val_ratio=0.05,
                server_val_distribution=distribution,
            )
            self.assertEqual(len(reference), 50)
            self.assertEqual(sum(counts), 50)

    def test_models_and_hypernetwork(self):
        self.assertEqual(
            sum(p.numel() for p in AggregationHyperNetwork(21).parameters()), 1473
        )
        for name, dataset, shape in [
            ("LeNet", "mnist", (2, 1, 28, 28)),
            ("VGG16", "svhn", (2, 3, 32, 32)),
        ]:
            with torch.no_grad():
                self.assertEqual(
                    tuple(build_model(name, dataset).eval()(torch.zeros(shape)).shape),
                    (2, 10),
                )


if __name__ == "__main__":
    unittest.main()
