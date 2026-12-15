"""Disjoint server-reference/client splits and reproducible data loaders."""

import random
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.201)
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.198, 0.201, 0.197)
NUM_CLASSES = 10


@dataclass
class FederatedData:
    train_loaders: list
    server_val_loader: DataLoader
    server_val_eval_loader: DataLoader
    test_loader: DataLoader
    client_features: torch.Tensor
    client_class_counts: torch.Tensor
    num_classes: int
    client_sizes: list
    client_indices: dict
    server_val_indices: list
    server_val_class_counts: list


FederatedCIFAR10Data = FederatedData


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _validation_total(labels, samples_per_class, server_val_ratio, num_classes):
    if server_val_ratio > 0:
        return max(int(round(len(labels) * server_val_ratio)), num_classes)
    return samples_per_class * num_classes


def _balanced_validation_counts(total_val, num_classes):
    base_count = total_val // num_classes
    remainder = total_val % num_classes
    counts = np.full(num_classes, base_count, dtype=np.int64)
    counts[:remainder] += 1
    return counts


def _dirichlet_validation_counts(total_val, num_classes, alpha, rng):
    proportions = rng.dirichlet(np.full(num_classes, alpha))
    raw_counts = proportions * total_val
    counts = np.floor(raw_counts).astype(np.int64)
    remainder = total_val - int(counts.sum())
    if remainder > 0:
        fractional_order = np.argsort(raw_counts - counts)[::-1]
        counts[fractional_order[:remainder]] += 1
    return counts


def validation_class_counts(
    labels, samples_per_class, server_val_ratio, num_classes, distribution, alpha, rng
):
    labels = np.asarray(labels)
    total_val = _validation_total(
        labels, samples_per_class, server_val_ratio, num_classes
    )
    if distribution == "balanced":
        counts = _balanced_validation_counts(total_val, num_classes)
    elif distribution == "dirichlet":
        counts = _dirichlet_validation_counts(total_val, num_classes, alpha, rng)
    else:
        raise ValueError(f"Unknown server validation distribution: {distribution}")
    class_sizes = np.bincount(labels, minlength=num_classes)
    for class_id, count in enumerate(counts):
        if count < 0:
            raise ValueError("Server validation sample counts cannot be negative")
        if class_sizes[class_id] <= count:
            raise ValueError(
                f"Class {class_id} has only {class_sizes[class_id]} samples; cannot reserve {count}"
            )
    return counts


def split_server_validation(
    labels,
    samples_per_class,
    rng,
    num_classes=NUM_CLASSES,
    server_val_ratio=0.0,
    server_val_distribution="balanced",
    server_val_alpha=1.0,
):
    """Reserve reference indices before partitioning the remaining training pool.

    A positive ratio overrides the per-class count. Changing this holdout also
    changes the client pool; this is not a fixed-pool sensitivity protocol.
    """
    labels = np.asarray(labels)
    val_counts = validation_class_counts(
        labels,
        samples_per_class,
        server_val_ratio,
        num_classes,
        server_val_distribution,
        server_val_alpha,
        rng,
    )
    server_indices = []
    client_pool = []
    for class_id in range(num_classes):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)
        val_count = int(val_counts[class_id])
        server_indices.extend(class_indices[:val_count].tolist())
        client_pool.extend(class_indices[val_count:].tolist())
    rng.shuffle(client_pool)
    return (np.asarray(client_pool), server_indices, val_counts.tolist())


def build_dirichlet_partition(
    labels,
    pool_indices,
    num_clients,
    beta,
    min_client_samples,
    rng,
    num_classes=NUM_CLASSES,
    max_attempts=1000,
):
    """Sample per-class allocations, retrying until every client is large enough.

    Clients already at the average pool size are masked for the next class.
    Fail explicitly after max_attempts rather than silently dropping samples.
    """
    average_size = len(pool_indices) / num_clients
    for _ in range(max_attempts):
        client_batches = [[] for _ in range(num_clients)]
        for class_id in range(num_classes):
            class_indices = pool_indices[labels[pool_indices] == class_id].copy()
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(num_clients, beta))
            under_average = np.asarray(
                [len(indices) < average_size for indices in client_batches],
                dtype=np.float64,
            )
            proportions *= under_average
            if proportions.sum() == 0:
                proportions = np.full(num_clients, 1.0 / num_clients)
            else:
                proportions /= proportions.sum()
            split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[
                :-1
            ]
            class_splits = np.split(class_indices, split_points)
            for client_id, split in enumerate(class_splits):
                client_batches[client_id].extend(split.tolist())
        if min(map(len, client_batches)) >= min_client_samples:
            return {
                client_id: rng.permutation(indices).tolist()
                for client_id, indices in enumerate(client_batches)
            }
    raise RuntimeError(
        f"Unable to create the requested Dirichlet partition after {max_attempts} attempts. Reduce --min_client_samples or increase --beta."
    )


def compute_client_features(client_indices, labels, num_classes=NUM_CLASSES):
    """Standardize [client fraction, class proportions] over all K clients."""
    total_samples = sum((len(indices) for indices in client_indices.values()))
    features = []
    for client_id in range(len(client_indices)):
        indices = client_indices[client_id]
        client_labels = labels[indices]
        class_distribution = np.bincount(client_labels, minlength=num_classes).astype(
            np.float32
        )
        class_distribution /= len(indices)
        data_fraction = len(indices) / total_samples
        features.append(np.concatenate([[data_fraction], class_distribution]))
    feature_tensor = torch.tensor(np.asarray(features), dtype=torch.float32)
    mean = feature_tensor.mean(dim=0, keepdim=True)
    std = feature_tensor.std(dim=0, keepdim=True, unbiased=False)
    return (feature_tensor - mean) / (std + 1e-08)


def compute_client_class_counts(client_indices, labels, num_classes=NUM_CLASSES):
    counts = []
    for client_id in range(len(client_indices)):
        client_labels = labels[client_indices[client_id]]
        counts.append(
            np.bincount(client_labels, minlength=num_classes).astype(np.float32)
        )
    return torch.tensor(np.asarray(counts), dtype=torch.float32)


def make_loader(dataset, batch_size, shuffle, seed, args):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        generator=generator,
        persistent_workers=False,
    )


def build_federated_cifar10(args):
    rng = np.random.default_rng(args.seed)
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    train_dataset = datasets.CIFAR10(
        args.data_root, train=True, download=args.download, transform=train_transform
    )
    train_eval_dataset = datasets.CIFAR10(
        args.data_root, train=True, download=False, transform=eval_transform
    )
    test_dataset = datasets.CIFAR10(
        args.data_root, train=False, download=args.download, transform=eval_transform
    )
    labels = np.asarray(train_dataset.targets)
    client_pool, server_val_indices, server_val_class_counts = split_server_validation(
        labels,
        args.server_val_per_class,
        rng,
        server_val_ratio=args.server_val_ratio,
        server_val_distribution=args.server_val_distribution,
        server_val_alpha=args.server_val_alpha,
    )
    client_indices = build_dirichlet_partition(
        labels, client_pool, args.K, args.beta, args.min_client_samples, rng
    )
    train_loaders = []
    for client_id in range(args.K):
        subset = Subset(train_dataset, client_indices[client_id])
        train_loaders.append(
            make_loader(
                subset, args.B, shuffle=True, seed=args.seed + client_id, args=args
            )
        )
    server_subset = Subset(train_eval_dataset, server_val_indices)
    server_val_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=True,
        seed=args.seed + 10000,
        args=args,
    )
    server_val_eval_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=False,
        seed=args.seed + 20000,
        args=args,
    )
    test_loader = make_loader(
        test_dataset,
        args.test_batch_size,
        shuffle=False,
        seed=args.seed + 30000,
        args=args,
    )
    return FederatedData(
        train_loaders=train_loaders,
        server_val_loader=server_val_loader,
        server_val_eval_loader=server_val_eval_loader,
        test_loader=test_loader,
        client_features=compute_client_features(client_indices, labels),
        client_class_counts=compute_client_class_counts(client_indices, labels),
        num_classes=NUM_CLASSES,
        client_sizes=[len(client_indices[i]) for i in range(args.K)],
        client_indices=client_indices,
        server_val_indices=server_val_indices,
        server_val_class_counts=server_val_class_counts,
    )


def build_federated_svhn(args):
    rng = np.random.default_rng(args.seed)
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)]
    )
    train_dataset = datasets.SVHN(
        args.data_root, split="train", download=args.download, transform=train_transform
    )
    train_eval_dataset = datasets.SVHN(
        args.data_root, split="train", download=False, transform=eval_transform
    )
    test_dataset = datasets.SVHN(
        args.data_root, split="test", download=args.download, transform=eval_transform
    )
    labels = np.asarray(train_dataset.labels)
    client_pool, server_val_indices, server_val_class_counts = split_server_validation(
        labels,
        args.server_val_per_class,
        rng,
        server_val_ratio=args.server_val_ratio,
        server_val_distribution=args.server_val_distribution,
        server_val_alpha=args.server_val_alpha,
    )
    client_indices = build_dirichlet_partition(
        labels, client_pool, args.K, args.beta, args.min_client_samples, rng
    )
    train_loaders = []
    for client_id in range(args.K):
        subset = Subset(train_dataset, client_indices[client_id])
        train_loaders.append(
            make_loader(
                subset, args.B, shuffle=True, seed=args.seed + client_id, args=args
            )
        )
    server_subset = Subset(train_eval_dataset, server_val_indices)
    server_val_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=True,
        seed=args.seed + 10000,
        args=args,
    )
    server_val_eval_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=False,
        seed=args.seed + 20000,
        args=args,
    )
    test_loader = make_loader(
        test_dataset,
        args.test_batch_size,
        shuffle=False,
        seed=args.seed + 30000,
        args=args,
    )
    return FederatedData(
        train_loaders=train_loaders,
        server_val_loader=server_val_loader,
        server_val_eval_loader=server_val_eval_loader,
        test_loader=test_loader,
        client_features=compute_client_features(client_indices, labels),
        client_class_counts=compute_client_class_counts(client_indices, labels),
        num_classes=NUM_CLASSES,
        client_sizes=[len(client_indices[i]) for i in range(args.K)],
        client_indices=client_indices,
        server_val_indices=server_val_indices,
        server_val_class_counts=server_val_class_counts,
    )


def build_federated_mnist(args):
    rng = np.random.default_rng(args.seed)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)]
    )
    train_dataset = datasets.MNIST(
        args.data_root, train=True, download=args.download, transform=transform
    )
    train_eval_dataset = datasets.MNIST(
        args.data_root, train=True, download=False, transform=transform
    )
    test_dataset = datasets.MNIST(
        args.data_root, train=False, download=args.download, transform=transform
    )
    labels = np.asarray(train_dataset.targets)
    client_pool, server_val_indices, server_val_class_counts = split_server_validation(
        labels,
        args.server_val_per_class,
        rng,
        server_val_ratio=args.server_val_ratio,
        server_val_distribution=args.server_val_distribution,
        server_val_alpha=args.server_val_alpha,
    )
    client_indices = build_dirichlet_partition(
        labels, client_pool, args.K, args.beta, args.min_client_samples, rng
    )
    train_loaders = []
    for client_id in range(args.K):
        subset = Subset(train_dataset, client_indices[client_id])
        train_loaders.append(
            make_loader(
                subset, args.B, shuffle=True, seed=args.seed + client_id, args=args
            )
        )
    server_subset = Subset(train_eval_dataset, server_val_indices)
    server_val_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=True,
        seed=args.seed + 10000,
        args=args,
    )
    server_val_eval_loader = make_loader(
        server_subset,
        args.val_batch_size,
        shuffle=False,
        seed=args.seed + 20000,
        args=args,
    )
    test_loader = make_loader(
        test_dataset,
        args.test_batch_size,
        shuffle=False,
        seed=args.seed + 30000,
        args=args,
    )
    return FederatedData(
        train_loaders=train_loaders,
        server_val_loader=server_val_loader,
        server_val_eval_loader=server_val_eval_loader,
        test_loader=test_loader,
        client_features=compute_client_features(client_indices, labels),
        client_class_counts=compute_client_class_counts(client_indices, labels),
        num_classes=NUM_CLASSES,
        client_sizes=[len(client_indices[i]) for i in range(args.K)],
        client_indices=client_indices,
        server_val_indices=server_val_indices,
        server_val_class_counts=server_val_class_counts,
    )
