# Reference Distribution

Run from the repository root. Create nohup_logs first. Commands cover representative CIFAR-10 and SVHN settings; the same flags work for MNIST + LeNet. Outputs are separated by configuration and seed. All comments and generated filenames are English.

```bash
mkdir -p nohup_logs
```

Reference size remains 2,000 by default, but changing membership also changes client data. A Dirichlet alpha is a sampling parameter, not a guaranteed divergence level; inspect logged class counts.

## cifar10 / --server_val_distribution balanced / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_cifar10_beta0.1_seed2020___server_val_distribution_balanced.out 2>&1 &
```

## cifar10 / --server_val_distribution balanced / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_cifar10_beta0.1_seed2021___server_val_distribution_balanced.out 2>&1 &
```

## cifar10 / --server_val_distribution balanced / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_cifar10_beta0.1_seed2022___server_val_distribution_balanced.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_cifar10_beta0.1_seed2020___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_cifar10_beta0.1_seed2021___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_cifar10_beta0.1_seed2022___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_cifar10_beta0.1_seed2020___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_cifar10_beta0.1_seed2021___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```

## cifar10 / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_cifar10_beta0.1_seed2022___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```

## svhn / --server_val_distribution balanced / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_svhn_beta0.1_seed2020___server_val_distribution_balanced.out 2>&1 &
```

## svhn / --server_val_distribution balanced / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_svhn_beta0.1_seed2021___server_val_distribution_balanced.out 2>&1 &
```

## svhn / --server_val_distribution balanced / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution balanced --log_dir "./outputs/valdist/__server_val_distribution_balanced/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_balanced_svhn_beta0.1_seed2022___server_val_distribution_balanced.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_svhn_beta0.1_seed2020___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_svhn_beta0.1_seed2021___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 1.0 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 1.0 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_1.0/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_1.0_svhn_beta0.1_seed2022___server_val_distribution_dirichlet___server_val_alpha_1_0.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_svhn_beta0.1_seed2020___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_svhn_beta0.1_seed2021___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```

## svhn / --server_val_distribution dirichlet --server_val_alpha 0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_distribution dirichlet --server_val_alpha 0.1 --log_dir "./outputs/valdist/__server_val_distribution_dirichlet___server_val_alpha_0.1/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valdist___server_val_distribution_dirichlet___server_val_alpha_0.1_svhn_beta0.1_seed2022___server_val_distribution_dirichlet___server_val_alpha_0_1.out 2>&1 &
```
