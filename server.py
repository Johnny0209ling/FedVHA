"""FedVHA orchestration, differentiable aggregation, and opt-in profiling."""

import copy
import csv
import logging
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call
from client import evaluate_batch, test, train
from get_data import (
    build_federated_cifar10,
    build_federated_mnist,
    build_federated_svhn,
)
from hypernetwork import AggregationHyperNetwork
from model import build_model

DYNAMIC_FEATURE_NAMES = (
    "final_loss",
    "loss_drop",
    "delta_norm",
    "delta_norm_ratio",
    "client_val_loss",
    "client_val_acc",
    "val_loss_gain",
    "val_acc_gain",
    "ema_val_loss_gain",
    "ema_val_acc_gain",
)


def set_random_seed(seed):
    """Seed the simulation without changing the original RNG call order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FedVHA:
    """Train a single global model with validation-guided hypernetwork aggregation."""

    def __init__(self, args):
        self.args = args
        self.args.device = torch.device(args.device)
        if self.args.device.type == "cuda" and (not torch.cuda.is_available()):
            raise RuntimeError(
                f"CUDA device requested but unavailable: {self.args.device}"
            )
        set_random_seed(args.seed)
        if args.dataset == "mnist":
            self.data = build_federated_mnist(args)
        elif args.dataset == "svhn":
            self.data = build_federated_svhn(args)
        else:
            self.data = build_federated_cifar10(args)
        if len(self.data.train_loaders) != args.K:
            raise RuntimeError(
                f"Expected {args.K} client loaders, got {len(self.data.train_loaders)}"
            )
        self.model = build_model(args.model, args.dataset).to(args.device)
        # Reuse one local model; client snapshots are detached CPU tensors.
        self.client_model = copy.deepcopy(self.model).to(args.device)
        self.param_names = tuple((name for name, _ in self.model.named_parameters()))
        self.param_name_set = set(self.param_names)
        sample_fractions = torch.tensor(self.data.client_sizes, dtype=torch.float32)
        sample_fractions = sample_fractions / sample_fractions.sum()
        self.dynamic_feature_dim = len(DYNAMIC_FEATURE_NAMES)
        self.static_feature_dim = self.data.client_features.shape[1]
        self.hypernetwork = None
        self.client_embedding = None
        self.client_embedding_head = None
        self.client_scalar_logits = None
        self.hn_optimizer = None
        if args.hn_ablation != "no_validation_feedback":
            if args.hn_ablation == "client_scalar":
                self.client_scalar_logits = torch.nn.Parameter(
                    torch.log(sample_fractions + 1e-12).to(args.device)
                )
                self.hn_optimizer = torch.optim.Adam(
                    [self.client_scalar_logits], lr=args.hn_lr
                )
            elif args.hn_ablation == "client_embedding":
                self.client_embedding = torch.nn.Embedding(
                    args.K, args.hn_hidden_dim
                ).to(args.device)
                self.client_embedding_head = torch.nn.Linear(args.hn_hidden_dim, 1).to(
                    args.device
                )
                self.hn_optimizer = torch.optim.Adam(
                    list(self.client_embedding.parameters())
                    + list(self.client_embedding_head.parameters()),
                    lr=args.hn_lr,
                )
            else:
                feature_dim = self._hypernetwork_feature_dim()
                self.hypernetwork = AggregationHyperNetwork(
                    feature_dim=feature_dim, hidden_dim=args.hn_hidden_dim
                ).to(args.device)
                self.hn_optimizer = torch.optim.Adam(
                    self.hypernetwork.parameters(), lr=args.hn_lr
                )
        self.client_val_ema = {}
        self.val_iter = iter(self.data.server_val_loader)
        self.logger = None
        self.run_dir = None
        self.server_profile_rows = []
        self._active_profile_row = None

    def server(self):
        """Run communication rounds; select checkpoints by validation accuracy."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger = self._create_logger(timestamp)
        clients_per_round = max(int(self.args.C * self.args.K), 1)
        if clients_per_round < 2:
            raise ValueError("FedVHA requires at least two clients per round")
        self.logger.info("=== Federated training configuration ===")
        self.logger.info(
            "algorithm=%s dataset=%s model=%s clients=%d clients_per_round=%d",
            self.args.algorithm,
            self.args.dataset,
            self.args.model,
            self.args.K,
            clients_per_round,
        )
        self.logger.info(
            "rounds=%d local_epochs=%d batch_size=%d client_lr=%g beta=%g seed=%d",
            self.args.r,
            self.args.E,
            self.args.B,
            self.args.lr,
            self.args.beta,
            self.args.seed,
        )
        self.logger.info(
            "test_interval=%d val_batch_size=%d optimizer=%s momentum=%g "
            "weight_decay=%g step_size=%d gamma=%g",
            self.args.test_interval,
            self.args.val_batch_size,
            self.args.optimizer,
            self.args.momentum,
            self.args.weight_decay,
            self.args.step_size,
            self.args.gamma,
        )
        self.logger.info(
            "client_train_samples=%d server_validation_samples=%d test_samples=%d",
            sum(self.data.client_sizes),
            len(self.data.server_val_indices),
            len(self.data.test_loader.dataset),
        )
        self.logger.info(
            "server_val_ratio=%g server_val_per_class=%d server_val_distribution=%s server_val_alpha=%g server_val_class_counts=%s",
            self.args.server_val_ratio,
            self.args.server_val_per_class,
            self.args.server_val_distribution,
            self.args.server_val_alpha,
            self.data.server_val_class_counts,
        )
        if (
            self.hypernetwork is not None
            or self.client_embedding is not None
            or self.client_scalar_logits is not None
        ):
            self.logger.info(
                "hn_lr=%g temperature=%g warmup=%d ramp=%d ablation=%s input_dim=%d static_features=%s dynamic_features=%s dynamic_feature_names=%s",
                self.args.hn_lr,
                self.args.hn_temperature,
                self.args.hn_warmup_rounds,
                self.args.hn_ramp_rounds,
                self.args.hn_ablation,
                self._hypernetwork_feature_dim(),
                self._uses_static_features(),
                self._uses_dynamic_features(),
                ",".join(DYNAMIC_FEATURE_NAMES),
            )
        else:
            self.logger.info(
                "hn_ablation=%s uses fixed FedAvg-style sample aggregation",
                self.args.hn_ablation,
            )
        if self.args.profile_server:
            self.logger.info(
                "server_profiling=enabled warmup_rounds=%d gpu=%s hypernetwork_trainable_params=%d",
                self.args.profile_warmup_rounds,
                self._profile_gpu_name(),
                self._profile_hypernetwork_params(),
            )
        best_val_acc = -1.0
        best_checkpoint = None
        latest_test_loss = float("nan")
        latest_test_acc = float("nan")
        for round_num in tqdm(range(1, self.args.r + 1), desc="Communication rounds"):
            selected_clients = random.sample(range(self.args.K), clients_per_round)
            if self.args.profile_server:
                self._active_profile_row = self._new_profile_row(
                    round_num, selected_clients
                )
            client_results = self.client_update(selected_clients, round_num)
            aggregate_profile = self._profile_phase_start()
            aggregate_info = self.server_aggregate(
                selected_clients, client_results, round_num
            )
            if self.args.profile_server:
                self._profile_phase_stop("aggregate", aggregate_profile)
                self._finalize_profile_row()
            val_loss, val_acc = test(
                self.args, self.model, self.data.server_val_eval_loader
            )
            if round_num % self.args.test_interval == 0 or round_num == self.args.r:
                latest_test_loss, latest_test_acc = test(
                    self.args, self.model, self.data.test_loader
                )
            self.logger.info(
                "round=%d selected=%s val_loss=%.6f val_acc=%.6f test_loss=%.6f test_acc=%.6f hn_loss=%.6f kl_loss=%.6f hn_alpha=%.4f delta_norm=%.6f weight_std=%.6f raw_weights=%s weights=%s",
                round_num,
                selected_clients,
                val_loss,
                val_acc,
                latest_test_loss,
                latest_test_acc,
                aggregate_info["hn_loss"],
                aggregate_info["kl_loss"],
                aggregate_info["hn_alpha"],
                aggregate_info["delta_g_norm"],
                aggregate_info["weight_std"],
                [round(value, 6) for value in aggregate_info["raw_weights"]],
                [round(value, 6) for value in aggregate_info["weights"]],
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_checkpoint = self.save_checkpoint(
                    f"best_round_{round_num}",
                    round_num,
                    {
                        "validation_loss": val_loss,
                        "validation_accuracy": val_acc,
                        "test_loss_at_save": latest_test_loss,
                        "test_accuracy_at_save": latest_test_acc,
                    },
                )
            if (
                self.args.checkpoint_interval > 0
                and round_num % self.args.checkpoint_interval == 0
            ):
                self.save_checkpoint(
                    f"checkpoint_round_{round_num}",
                    round_num,
                    {"validation_loss": val_loss, "validation_accuracy": val_acc},
                )
        self.save_checkpoint(
            "final_model",
            self.args.r,
            {
                "best_validation_accuracy": best_val_acc,
                "best_checkpoint": best_checkpoint,
                "final_test_loss": latest_test_loss,
                "final_test_accuracy": latest_test_acc,
            },
        )
        self.logger.info(
            "training_complete best_val_acc=%.6f best_checkpoint=%s",
            best_val_acc,
            best_checkpoint,
        )
        if self.args.profile_server:
            self._write_server_profile()
        return self.model

    def client_update(self, selected_clients, round_num):
        """Train selected clients and compute server-side validation feedback.

        All clients share one feedback batch in a round. These evaluations
        use server reference samples, not a client-local validation split.
        """
        prepare_profile = self._profile_phase_start()
        feature_data, feature_target = self._next_validation_batch()
        global_val_loss, global_val_acc = evaluate_batch(
            self.model, feature_data, feature_target
        )
        global_state_cpu = self._snapshot_state(self.model)
        global_state_device = self.model.state_dict()
        train_start_state_cpu = global_state_cpu
        train_start_state_device = global_state_device
        if self.args.profile_server:
            self._profile_phase_stop("prepare", prepare_profile)
        results = []
        for client_id in selected_clients:
            client_seed = self.args.seed + round_num * self.args.K + client_id
            torch.manual_seed(client_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(client_seed)
                torch.cuda.manual_seed_all(client_seed)
            self.client_model.load_state_dict(train_start_state_device, strict=True)
            train_kwargs = {"client_id": client_id}
            train_stats = train(
                self.args,
                self.client_model,
                self.data.train_loaders[client_id],
                **train_kwargs,
            )
            post_client_profile = self._profile_phase_start()
            client_val_loss, client_val_acc = evaluate_batch(
                self.client_model, feature_data, feature_target
            )
            local_state_cpu = self._snapshot_state(self.client_model)
            delta_norm = self._parameter_delta_norm(
                train_start_state_cpu, local_state_cpu
            )
            val_loss_gain = global_val_loss - client_val_loss
            val_acc_gain = client_val_acc - global_val_acc
            previous = self.client_val_ema.get(client_id)
            if previous is None:
                ema_loss_gain = val_loss_gain
                ema_acc_gain = val_acc_gain
            else:
                momentum = self.args.val_ema_momentum
                ema_loss_gain = (
                    momentum * previous["ema_val_loss_gain"]
                    + (1.0 - momentum) * val_loss_gain
                )
                ema_acc_gain = (
                    momentum * previous["ema_val_acc_gain"]
                    + (1.0 - momentum) * val_acc_gain
                )
            self.client_val_ema[client_id] = {
                "ema_val_loss_gain": ema_loss_gain,
                "ema_val_acc_gain": ema_acc_gain,
            }
            results.append(
                {
                    "client_id": client_id,
                    "state": local_state_cpu,
                    "delta_norm": delta_norm,
                    **train_stats,
                    "client_val_loss": client_val_loss,
                    "client_val_acc": client_val_acc,
                    "val_loss_gain": val_loss_gain,
                    "val_acc_gain": val_acc_gain,
                    "ema_val_loss_gain": ema_loss_gain,
                    "ema_val_acc_gain": ema_acc_gain,
                }
            )
            if self.args.profile_server:
                self._profile_phase_stop("post_client", post_client_profile)
        return {
            "global_state": global_state_cpu,
            "clients": results,
            "feature_global_val_loss": global_val_loss,
            "feature_global_val_acc": global_val_acc,
        }

    def server_aggregate(self, selected_clients, client_results, round_num):
        """Learn aggregation weights while treating client snapshots as constants.

        The hypernetwork step affects future rounds. The current round loads
        the state constructed before that step; it is not recomputed.
        """
        sample_counts = torch.tensor(
            [self.data.client_sizes[client_id] for client_id in selected_clients],
            dtype=torch.float32,
            device=self.args.device,
        )
        fedavg_weights = sample_counts / sample_counts.sum()
        if (
            self.hypernetwork is None
            and self.client_embedding is None
            and (self.client_scalar_logits is None)
        ):
            aggregation_weights = fedavg_weights
            hn_alpha = 0.0
            with torch.no_grad():
                new_state, delta_g_norm = self._weighted_state(
                    client_results["global_state"],
                    client_results["clients"],
                    aggregation_weights,
                )
            hn_loss_value = 0.0
            kl_loss_value = 0.0
            raw_weights = fedavg_weights
        else:
            logits = self._aggregation_logits(
                selected_clients, client_results["clients"]
            )
            raw_weights = F.softmax(logits / self.args.hn_temperature, dim=0)
            if round_num <= self.args.hn_warmup_rounds:
                hn_alpha = 0.0
            else:
                hn_alpha = min(
                    1.0,
                    (round_num - self.args.hn_warmup_rounds)
                    / max(self.args.hn_ramp_rounds, 1),
                )
            aggregation_weights = (
                1.0 - hn_alpha
            ) * fedavg_weights + hn_alpha * raw_weights
            new_state, delta_g_norm = self._weighted_state(
                client_results["global_state"],
                client_results["clients"],
                aggregation_weights,
            )
            validation_loss = self._functional_validation_loss(new_state)
            entropy = -(raw_weights * torch.log(raw_weights + 1e-08)).sum()
            kl_loss = (
                raw_weights
                * (torch.log(raw_weights + 1e-08) - torch.log(fedavg_weights + 1e-08))
            ).sum()
            entropy_coef = self.args.entropy_coef
            kl_coef = self.args.kl_coef
            if self.args.hn_ablation == "no_regularization":
                entropy_coef = 0.0
                kl_coef = 0.0
            hn_loss = validation_loss - entropy_coef * entropy + kl_coef * kl_loss
            self.hn_optimizer.zero_grad(set_to_none=True)
            hn_loss.backward()
            self.hn_optimizer.step()
            hn_loss_value = hn_loss.item()
            kl_loss_value = kl_loss.item()
        current_state = self.model.state_dict()
        detached_state = {
            name: value.detach().to(
                device=current_state[name].device, dtype=current_state[name].dtype
            )
            for name, value in new_state.items()
        }
        self.model.load_state_dict(detached_state, strict=True)
        return {
            "hn_loss": hn_loss_value,
            "kl_loss": kl_loss_value,
            "hn_alpha": hn_alpha,
            "delta_g_norm": delta_g_norm,
            "raw_weights": raw_weights.detach().cpu().tolist(),
            "weights": aggregation_weights.detach().cpu().tolist(),
            "weight_std": aggregation_weights.detach().std(unbiased=False).item(),
        }

    def _uses_static_features(self):
        return self.args.hn_ablation not in {
            "no_static",
            "client_embedding",
            "client_scalar",
        }

    def _uses_dynamic_features(self):
        return self.args.hn_ablation not in {
            "no_dynamic",
            "client_embedding",
            "client_scalar",
        }

    def _hypernetwork_feature_dim(self):
        if self.args.hn_ablation == "client_embedding":
            return self.args.hn_hidden_dim
        if self.args.hn_ablation == "client_scalar":
            return 1
        feature_dim = 0
        if self._uses_static_features():
            feature_dim += self.static_feature_dim
        if self._uses_dynamic_features():
            feature_dim += self.dynamic_feature_dim
        return feature_dim

    def _build_hypernetwork_features(self, selected_clients, client_results):
        features = []
        if self._uses_static_features():
            features.append(
                self.data.client_features[selected_clients].to(self.args.device)
            )
        if self._uses_dynamic_features():
            features.append(self._build_dynamic_features(client_results))
        if not features:
            raise RuntimeError("FedVHA needs at least one feature group")
        return torch.cat(features, dim=1)

    def _aggregation_logits(self, selected_clients, client_results):
        if self.args.hn_ablation == "client_scalar":
            client_ids = torch.tensor(
                selected_clients, dtype=torch.long, device=self.args.device
            )
            return self.client_scalar_logits[client_ids]
        if self.args.hn_ablation == "client_embedding":
            client_ids = torch.tensor(
                selected_clients, dtype=torch.long, device=self.args.device
            )
            embeddings = self.client_embedding(client_ids)
            return self.client_embedding_head(embeddings).squeeze(-1)
        feature_matrix = self._build_hypernetwork_features(
            selected_clients, client_results
        )
        return self.hypernetwork(feature_matrix)

    def _weighted_state(self, global_state, client_results, weights, update_scale=1.0):
        """Apply differentiable weights to parameters, but not model buffers."""
        new_state = {}
        delta_square_sum = 0.0
        # BatchNorm statistics must not receive hypernetwork gradients.
        buffer_weights = weights.detach()
        for name, global_value_cpu in global_state.items():
            global_value = global_value_cpu.to(self.args.device)
            local_values = [
                result["state"][name].to(self.args.device) for result in client_results
            ]
            if name in self.param_name_set:
                aggregate_delta = torch.zeros_like(global_value)
                for position, local_value in enumerate(local_values):
                    aggregate_delta = aggregate_delta + weights[position] * (
                        local_value.to(global_value.dtype) - global_value
                    )
                aggregate_delta = update_scale * aggregate_delta
                new_state[name] = global_value + aggregate_delta
                delta_square_sum += (
                    aggregate_delta.detach().float().square().sum().item()
                )
            elif torch.is_floating_point(global_value):
                aggregated_buffer = torch.zeros_like(global_value)
                for position, local_value in enumerate(local_values):
                    aggregated_buffer = aggregated_buffer + buffer_weights[
                        position
                    ] * local_value.to(global_value.dtype)
                new_state[name] = aggregated_buffer.detach()
            else:
                new_state[name] = (
                    torch.stack(local_values, dim=0).max(dim=0).values.detach()
                )
        return (new_state, math.sqrt(delta_square_sum))

    def _functional_validation_loss(self, state):
        """Evaluate a functional state without loading it into the task model."""
        differentiable_buffers = [
            name
            for name, value in state.items()
            if name not in self.param_name_set and value.requires_grad
        ]
        if differentiable_buffers:
            raise RuntimeError(
                "Model buffers unexpectedly require gradients: "
                + ", ".join(differentiable_buffers[:5])
            )
        was_training = self.model.training
        self.model.eval()
        losses = []
        for _ in range(self.args.hn_val_batches):
            data, target = self._next_validation_batch()
            logits = functional_call(self.model, state, (data,))
            losses.append(F.cross_entropy(logits, target.long()))
        if was_training:
            self.model.train()
        return torch.stack(losses).mean()

    def _build_dynamic_features(self, client_results):
        """Return float32 features standardized over this round's participants."""
        mean_delta_norm = (
            np.mean([result["delta_norm"] for result in client_results]) + 1e-08
        )
        rows = []
        for result in client_results:
            rows.append(
                [
                    result["final_loss"],
                    result["loss_drop"],
                    result["delta_norm"],
                    result["delta_norm"] / mean_delta_norm,
                    result["client_val_loss"],
                    result["client_val_acc"],
                    result["val_loss_gain"],
                    result["val_acc_gain"],
                    result["ema_val_loss_gain"],
                    result["ema_val_acc_gain"],
                ]
            )
        features = torch.tensor(rows, dtype=torch.float32, device=self.args.device)
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True, unbiased=False)
        return (features - mean) / (std + 1e-08)

    def _next_validation_batch(self):
        try:
            data, target = next(self.val_iter)
        except StopIteration:
            self.val_iter = iter(self.data.server_val_loader)
            data, target = next(self.val_iter)
        return (
            data.to(self.args.device, non_blocking=self.args.pin_memory),
            target.to(self.args.device, non_blocking=self.args.pin_memory),
        )

    def _parameter_delta_norm(self, global_state, local_state):
        square_sum = 0.0
        for name in self.param_names:
            delta = local_state[name].float() - global_state[name].float()
            square_sum += delta.square().sum().item()
        return math.sqrt(square_sum)

    @staticmethod
    def _snapshot_state(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _profile_cuda_enabled(self):
        return (
            self.args.profile_server
            and self.args.device.type == "cuda"
            and torch.cuda.is_available()
        )

    def _profile_gpu_name(self):
        if self.args.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(self.args.device)
        return "none"

    def _profile_hypernetwork_params(self):
        modules = [self.hypernetwork, self.client_embedding, self.client_embedding_head]
        total = 0
        for module in modules:
            if module is not None:
                total += sum(
                    (
                        parameter.numel()
                        for parameter in module.parameters()
                        if parameter.requires_grad
                    )
                )
        if self.client_scalar_logits is not None:
            total += self.client_scalar_logits.numel()
        return total

    def _new_profile_row(self, round_num, selected_clients):
        return {
            "round": round_num,
            "method": self.args.algorithm,
            "is_warmup": round_num <= self.args.profile_warmup_rounds,
            "selected_clients": ";".join((str(client) for client in selected_clients)),
            "server_prepare_time_seconds": 0.0,
            "server_post_client_time_seconds": 0.0,
            "server_aggregate_time_seconds": 0.0,
            "server_total_time_seconds": 0.0,
            "server_peak_allocated_mb": 0.0,
            "server_peak_reserved_mb": 0.0,
            "server_incremental_peak_allocated_mb": 0.0,
        }

    def _profile_phase_start(self):
        """Synchronize and reset peaks only when profiling is explicitly enabled."""
        if not self.args.profile_server:
            return None
        allocated_start = 0
        if self._profile_cuda_enabled():
            torch.cuda.synchronize(self.args.device)
            allocated_start = torch.cuda.memory_allocated(self.args.device)
            torch.cuda.reset_peak_memory_stats(self.args.device)
        return {"start": time.perf_counter(), "allocated_start": allocated_start}

    def _profile_phase_stop(self, stage, token):
        """Sum phase times and retain maxima, not sums, of memory peaks."""
        if not self.args.profile_server or token is None:
            return
        if self._profile_cuda_enabled():
            torch.cuda.synchronize(self.args.device)
        elapsed = time.perf_counter() - token["start"]
        peak_allocated = 0
        peak_reserved = 0
        incremental_peak = 0
        if self._profile_cuda_enabled():
            peak_allocated = torch.cuda.max_memory_allocated(self.args.device)
            peak_reserved = torch.cuda.max_memory_reserved(self.args.device)
            incremental_peak = max(0, peak_allocated - token["allocated_start"])
        elapsed_key = f"server_{stage}_time_seconds"
        self._active_profile_row[elapsed_key] += elapsed
        mib = 1024.0 * 1024.0
        self._active_profile_row["server_peak_allocated_mb"] = max(
            self._active_profile_row["server_peak_allocated_mb"], peak_allocated / mib
        )
        self._active_profile_row["server_peak_reserved_mb"] = max(
            self._active_profile_row["server_peak_reserved_mb"], peak_reserved / mib
        )
        self._active_profile_row["server_incremental_peak_allocated_mb"] = max(
            self._active_profile_row["server_incremental_peak_allocated_mb"],
            incremental_peak / mib,
        )

    def _finalize_profile_row(self):
        row = self._active_profile_row
        if row is None:
            return
        row["server_total_time_seconds"] = (
            row["server_prepare_time_seconds"]
            + row["server_post_client_time_seconds"]
            + row["server_aggregate_time_seconds"]
        )
        self.server_profile_rows.append(row)
        self._active_profile_row = None

    def _server_profile_path(self):
        beta_text = f"{self.args.beta:g}"
        filename = f"server_profile_{self.args.algorithm}_{self.args.dataset}_{self.args.model}_beta{beta_text}_seed{self.args.seed}.csv"
        return os.path.join(self.run_dir, filename)

    def _write_server_profile(self):
        if not self.server_profile_rows:
            return
        fieldnames = [
            "round",
            "method",
            "is_warmup",
            "selected_clients",
            "server_prepare_time_seconds",
            "server_post_client_time_seconds",
            "server_aggregate_time_seconds",
            "server_total_time_seconds",
            "server_peak_allocated_mb",
            "server_peak_reserved_mb",
            "server_incremental_peak_allocated_mb",
        ]
        profile_path = self._server_profile_path()
        with open(profile_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.server_profile_rows)
        self.logger.info("server_profile_csv=%s", profile_path)
        self._log_server_profile_summary()

    def _profile_mean_std(self, rows, key):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        if values.size == 0:
            return (0.0, 0.0)
        mean = float(values.mean())
        if values.size == 1:
            return (mean, 0.0)
        return (mean, float(values.std(ddof=1)))

    def _log_server_profile_summary(self):
        rows = [row for row in self.server_profile_rows if not row["is_warmup"]]
        self.logger.info(
            "server_profile_summary effective_rounds=%d warmup_rounds=%d gpu=%s hypernetwork_trainable_params=%d",
            len(rows),
            self.args.profile_warmup_rounds,
            self._profile_gpu_name(),
            self._profile_hypernetwork_params(),
        )
        metrics = [
            ("server_total_time_seconds", "server_total_time"),
            ("server_prepare_time_seconds", "server_prepare_time"),
            ("server_post_client_time_seconds", "server_post_client_time"),
            ("server_aggregate_time_seconds", "server_aggregate_time"),
            ("server_peak_allocated_mb", "server_peak_allocated_mb"),
            ("server_peak_reserved_mb", "server_peak_reserved_mb"),
            (
                "server_incremental_peak_allocated_mb",
                "server_incremental_peak_allocated_mb",
            ),
        ]
        for key, label in metrics:
            mean, std = self._profile_mean_std(rows, key)
            self.logger.info("%s_mean=%.6f %s_std=%.6f", label, mean, label, std)

    def save_checkpoint(self, prefix, round_num, metadata=None):
        """Save a training snapshot; resuming a run is not implemented."""
        checkpoint_dir = self.run_dir or self.args.log_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"{prefix}.pth")
        checkpoint = {
            "round": round_num,
            "algorithm": self.args.algorithm,
            "args": vars(self.args),
            "global_model": self.model.state_dict(),
            "metadata": metadata or {},
        }
        if self.hypernetwork is not None:
            checkpoint["hypernetwork"] = self.hypernetwork.state_dict()
            checkpoint["hn_optimizer"] = self.hn_optimizer.state_dict()
        if self.client_embedding is not None:
            checkpoint["client_embedding"] = self.client_embedding.state_dict()
            checkpoint["client_embedding_head"] = (
                self.client_embedding_head.state_dict()
            )
            checkpoint["hn_optimizer"] = self.hn_optimizer.state_dict()
        if self.client_scalar_logits is not None:
            checkpoint["client_scalar_logits"] = (
                self.client_scalar_logits.detach().cpu()
            )
            checkpoint["hn_optimizer"] = self.hn_optimizer.state_dict()
        torch.save(checkpoint, path)
        return path

    def _create_logger(self, timestamp):
        self.run_dir = os.path.join(
            self.args.log_dir, f"{self.args.algorithm}_{timestamp}"
        )
        os.makedirs(self.run_dir, exist_ok=True)
        log_path = os.path.join(self.run_dir, "training.log")
        logger = logging.getLogger(f"federated.{timestamp}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger
