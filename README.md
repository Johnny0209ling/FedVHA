# FedVHA

Validation-guided hypernetwork aggregation for a **single global model** under non-IID federated learning.

This repository contains FedVHA training, ablations, reference-set experiments, server profiling, and offline analysis. Baseline training code, datasets, checkpoints, logs, tables, and generated figures are **not distributed**.

## Installation

Use Python 3.10+ in a dedicated environment. Install a compatible PyTorch/torchvision pair for your CPU or CUDA platform using the [PyTorch installer](https://pytorch.org/get-started/locally/), then install requirements:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
```

Analysis dependencies are optional for training. Historical paper-run environment versions must be checked against the original execution environment; code alone cannot establish them. Exact reproducibility across library versions and hardware is not guaranteed.

## Data Preparation

| Dataset | Model | Official train | Official test | Default reference | Default client pool |
| --- | --- | ---: | ---: | ---: | ---: |
| MNIST | custom LeNet | 60,000 | 10,000 | 2,000 | 58,000 |
| CIFAR-10 | custom VGG16 with BatchNorm | 50,000 | 10,000 | 2,000 | 48,000 |
| SVHN | custom VGG16 with BatchNorm | 73,257 | 26,032 | 2,000 | 71,257 |

Torchvision downloads into `--data_root` unless `--no_download` is specified. SVHN uses `train`, not `extra`. Models are initialized from scratch, without pretrained weights.

Reference samples are reserved from the official training split and removed **before** client Dirichlet partitioning. The official test split remains separate. Default reference sampling is balanced with 200 samples per class. A positive `--server_val_ratio` overrides that count: total size is `max(round(N_train * ratio), 10)`. Balanced sampling distributes remainder samples among the first classes. Shifted priors use `--server_val_distribution dirichlet --server_val_alpha VALUE`. Infeasible class counts raise an error.

Changing the reference holdout changes the remaining client pool; these are **not fixed-client-pool interventions**. A zero ratio selects per-class mode, not an empty reference set. Every variant requires labeled server-reference data.

CIFAR-10 local augmentation uses random crop and horizontal flip; SVHN uses random crop without flipping; MNIST uses normalization without augmentation. Reference and test loaders use evaluation transforms.

## Quick Start

Run commands from the repository root:

```bash
python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --data_root ./data --log_dir ./outputs/quickstart
```

For MNIST use `--dataset mnist --model LeNet`; for SVHN use `--dataset svhn --model VGG16`. Use `--device cpu` without CUDA. Default training has 300 rounds; `--r 2` is a short integration check, not a paper result. The only algorithm value is `fedvha`.

## Configuration

Run `python main.py --help` for all options.

| Arguments | Defaults | Meaning |
| --- | --- | --- |
| `--K`, `--C` | 100, 0.1 | Clients and participation fraction |
| `--E`, `--r` | 5, 300 | Local epochs and communication rounds |
| `--B`, `--lr` | 50, 0.01 | Local batch size and learning rate |
| `--optimizer` | sgd | Fresh optimizer for each local train call |
| `--momentum`, `--weight_decay` | 0.9, 0.0001 | Local optimizer settings |
| `--step_size`, `--gamma` | 10, 0.5 | Local-epoch StepLR interval and decay |
| `--seed`, `--beta` | 2020, 0.1 | Seed and client Dirichlet concentration |
| `--min_client_samples` | 20 | Minimum size; up to 1,000 partition attempts |
| `--server_val_per_class`, `--server_val_ratio` | 200, 0 | Reference holdout controls |
| `--server_val_distribution`, `--server_val_alpha` | balanced, 1.0 | Reference prior |
| `--val_batch_size`, `--test_batch_size` | 256, 1000 | Evaluation batch sizes |
| `--hn_hidden_dim`, `--hn_lr` | 64, 0.001 | Hypernetwork width and Adam learning rate |
| `--hn_temperature` | 1.5 | Weight softmax temperature |
| `--entropy_coef`, `--kl_coef` | 0.001, 0.01 | Regularization coefficients |
| `--hn_val_batches` | 1 | Reference batches per hypernetwork objective |
| `--hn_warmup_rounds`, `--hn_ramp_rounds` | 0, 0 | Mixing schedule; default alpha=1 |
| `--val_ema_momentum` | 0.9 | Validation gain EMA coefficient |
| `--test_interval`, `--checkpoint_interval` | 1, 10 | Evaluation/checkpoint intervals |
| `--profile_server`, `--profile_warmup_rounds` | off, 5 | Profiling and excluded initial rounds |

Local StepLR restarts for each client call. With E=5 and step_size=10 it does not decay update learning rates. Hypernetwork Adam uses default betas/epsilon, zero weight decay, no scheduler, no gradient clipping, and no AMP.

Outputs go to `LOG_DIR/fedvha_TIMESTAMP/`. Best checkpoints use full reference accuracy, not best test accuracy. There is no early stopping. Checkpoints are snapshots; exact resume is not implemented.

## Reproduction Commands

- [Main experiments](experiments/main_experiments.md): three datasets, beta values and seeds.
- [Reference size](experiments/validation_size.md): ratios 0.001/0.01/0.05/0.1.
- [Reference distribution](experiments/validation_shift.md): balanced and shifted priors.
- [Ablations](experiments/ablations.md): variants and exact semantics.
- [Server profiling](experiments/server_profiling.md): exclusive-GPU instructions.

Commands are in Markdown, not shell scripts. Read the [experimental protocol](docs/experimental_protocol.md) before comparing runs. No precomputed results are included.

## Analysis and Metrics

Supply your own logs and choose a root containing only the intended experiment family:

```bash
python -m analysis.analyze_experiments --log-root ./outputs/main --output-dir ./outputs/main_analysis --expected-rounds 300 --seeds 2020 2021 2022
```

This writes one `all_metrics.csv` and PNG curves. Nonempty output directories are rejected. Duplicate runs, invalid accuracies, missing/duplicate rounds and unexpected seed sets fail explicitly. Reference configurations and ablations are grouped separately. External baseline logs are supported without bundling their training code. Historical method names are normalized only when reading old logs.

- Final: raw accuracy at the final communication round.
- Best: maximum raw test accuracy, descriptive only, not checkpoint selection.
- Normalized accuracy AUC: arithmetic mean of raw per-round accuracies.
- Mean +/- SD: calculate each metric per seed, then sample SD (`ddof=1`); table values are percentages.

Curves first average seeds per round and then apply a 30-round moving average. Shading is +/- temporal population SD inside that window, **not across-seed uncertainty or a confidence interval**. Beta-specific colors follow the existing paper plots. Metrics never use smoothed data. Per-round testing is required; sparse-evaluation logs must not be treated as per-round AUC.

## Server Profiling

```bash
python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --beta 0.1 --seed 2022 --profile_server --profile_warmup_rounds 5 --data_root ./data --log_dir ./outputs/profile
```

This uses 200 reference samples per class, **not** ratio 0.001. Use an exclusive GPU with one profiling process at a time.

```bash
python -m analysis.analyze_profiles --input-dir ./outputs/profile --output-dir ./outputs/profile_analysis
```

Time sums prepare, post-client and aggregation phases, excluding local SGD, end-of-round full reference/test evaluation, logging, saving and CSV writing. CUDA synchronizes at phase boundaries. Round memory peaks are maxima across phases, not sums. Historical `_mb` fields use **MiB** (1024 squared bytes). CPU GPU-memory values are zero. All rounds are saved; warm-up is excluded from summaries. Profiling is off unless requested.

## Code and Tests

Training modules stay in the root. `experiments/` contains commands, `analysis/` offline tools, `docs/` implementation notes, and `tests/` synthetic tests.

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

Read [implementation notes](docs/implementation_notes.md) for features, gradients and ablations. Tests do not download production datasets.

## Limitations and Attribution

This is centralized FL simulation, not distributed networking. The coordinator directly accesses client loaders and snapshots. It requires labeled server-reference data and implements neither a reference-free method nor formal privacy guarantees. Equal seeds alone do not prove identical participation across independent implementations.

The repository uses the [MIT license](LICENSE). Obtain baseline implementations and licenses separately. A paper citation should be added once bibliographic metadata is finalized; no venue or DOI is asserted here.
