"""Public FedVHA command-line configuration and input validation."""

import argparse
import torch


def args_parser():
    """Parse experiment arguments while preserving the paper defaults."""
    parser = argparse.ArgumentParser(description="FedVHA research experiments")
    parser.add_argument("--algorithm", choices=["fedvha"], default="fedvha")
    parser.add_argument(
        "--dataset", choices=["cifar10", "mnist", "svhn"], default="cifar10"
    )
    parser.add_argument("--E", type=int, default=5, help="local epochs")
    parser.add_argument("--r", type=int, default=300, help="communication rounds")
    parser.add_argument("--K", type=int, default=100, help="number of clients")
    parser.add_argument("--C", type=float, default=0.1, help="client sampling rate")
    parser.add_argument("--B", type=int, default=50, help="local batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="client learning rate")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument(
        "--step_size", type=int, default=10, help="local scheduler step size"
    )
    parser.add_argument(
        "--gamma", type=float, default=0.5, help="local scheduler decay"
    )
    parser.add_argument("--model", choices=["VGG16", "LeNet"], default="VGG16")
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, for example cpu or cuda:0",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--no_download", action="store_false", dest="download")
    parser.set_defaults(download=True)
    parser.add_argument(
        "--beta", type=float, default=0.1, help="Dirichlet concentration"
    )
    parser.add_argument("--min_client_samples", type=int, default=20)
    parser.add_argument("--server_val_per_class", type=int, default=200)
    parser.add_argument(
        "--server_val_ratio",
        type=float,
        default=0.0,
        help="hold out this fraction of the original training split; overrides --server_val_per_class when positive",
    )
    parser.add_argument(
        "--server_val_distribution",
        choices=["balanced", "dirichlet"],
        default="balanced",
        help="class distribution used to construct the server validation set",
    )
    parser.add_argument(
        "--server_val_alpha",
        type=float,
        default=1.0,
        help="Dirichlet concentration for --server_val_distribution dirichlet",
    )
    parser.add_argument("--val_batch_size", type=int, default=256)
    parser.add_argument("--test_batch_size", type=int, default=1000)
    parser.add_argument("--hn_hidden_dim", type=int, default=64)
    parser.add_argument("--hn_lr", type=float, default=0.001)
    parser.add_argument("--hn_temperature", type=float, default=1.5)
    parser.add_argument("--entropy_coef", type=float, default=0.001)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--hn_warmup_rounds", type=int, default=0)
    parser.add_argument("--hn_ramp_rounds", type=int, default=0)
    parser.add_argument("--hn_val_batches", type=int, default=1)
    parser.add_argument("--val_ema_momentum", type=float, default=0.9)
    parser.add_argument(
        "--hn_ablation",
        choices=[
            "full",
            "no_dynamic",
            "no_static",
            "no_regularization",
            "no_validation_feedback",
            "client_embedding",
            "client_scalar",
        ],
        default="full",
        help="FedVHA ablation variant",
    )
    parser.add_argument("--log_dir", default="./log_")
    parser.add_argument("--checkpoint_interval", type=int, default=10)
    parser.add_argument(
        "--test_interval",
        type=int,
        default=1,
        help="evaluate the untouched test set every N rounds",
    )
    parser.add_argument(
        "--profile_server",
        action="store_true",
        help="record per-round server time and CUDA memory profiling metrics",
    )
    parser.add_argument(
        "--profile_warmup_rounds",
        type=int,
        default=5,
        help="number of initial rounds excluded from server profiling summary",
    )
    args = parser.parse_args()
    if not 0 < args.C <= 1:
        parser.error("--C must be in (0, 1]")
    if args.beta <= 0:
        parser.error("--beta must be positive")
    if args.server_val_per_class < 0:
        parser.error("--server_val_per_class cannot be negative")
    if not 0 <= args.server_val_ratio < 1:
        parser.error("--server_val_ratio must be in [0, 1)")
    if args.server_val_alpha <= 0:
        parser.error("--server_val_alpha must be positive")
    if args.E <= 0 or args.r <= 0 or args.B <= 0:
        parser.error("--E, --r, and --B must be positive")
    if args.hn_temperature <= 0:
        parser.error("--hn_temperature must be positive")
    if args.hn_val_batches <= 0:
        parser.error("--hn_val_batches must be positive")
    if not 0 <= args.val_ema_momentum < 1:
        parser.error("--val_ema_momentum must be in [0, 1)")
    if args.test_interval <= 0:
        parser.error("--test_interval must be positive")
    if args.checkpoint_interval < 0:
        parser.error("--checkpoint_interval cannot be negative")
    if args.profile_warmup_rounds < 0:
        parser.error("--profile_warmup_rounds cannot be negative")
    if args.dataset == "mnist" and args.model != "LeNet":
        parser.error("MNIST currently supports --model LeNet")
    if args.dataset == "svhn" and args.model == "LeNet":
        parser.error("SVHN currently supports VGG models")
    if args.dataset == "cifar10" and args.model == "LeNet":
        parser.error("CIFAR-10 currently supports VGG models")
    if int(args.C * args.K) < 2:
        parser.error("FedVHA needs at least two selected clients per round")
    if args.K <= 0 or args.min_client_samples <= 0:
        parser.error("--K and --min_client_samples must be positive")
    if args.val_batch_size <= 0 or args.test_batch_size <= 0:
        parser.error("Evaluation batch sizes must be positive")
    if args.server_val_ratio == 0 and args.server_val_per_class == 0:
        parser.error("FedVHA requires a non-empty labeled server reference set")
    return args
