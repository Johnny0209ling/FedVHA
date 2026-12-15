# Reference Size

Run from the repository root. Create nohup_logs first. Commands cover representative CIFAR-10 and SVHN settings; the same flags work for MNIST + LeNet. Outputs are separated by configuration and seed. All comments and generated filenames are English.

```bash
mkdir -p nohup_logs
```

A positive ratio overrides per-class mode. Changing the holdout also changes the client pool. Ratio 0 is not a no-reference setting. Do not claim a fixed-pool size effect.

## cifar10 / --server_val_ratio 0.001 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_cifar10_beta0.1_seed2020___server_val_ratio_0_001.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.001 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_cifar10_beta0.1_seed2021___server_val_ratio_0_001.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.001 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_cifar10_beta0.1_seed2022___server_val_ratio_0_001.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.01 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_cifar10_beta0.1_seed2020___server_val_ratio_0_01.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.01 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_cifar10_beta0.1_seed2021___server_val_ratio_0_01.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.01 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_cifar10_beta0.1_seed2022___server_val_ratio_0_01.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.05 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_cifar10_beta0.1_seed2020___server_val_ratio_0_05.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.05 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_cifar10_beta0.1_seed2021___server_val_ratio_0_05.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.05 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_cifar10_beta0.1_seed2022___server_val_ratio_0_05.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_cifar10_beta0.1_seed2020___server_val_ratio_0_1.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_cifar10_beta0.1_seed2021___server_val_ratio_0_1.out 2>&1 &
```

## cifar10 / --server_val_ratio 0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_cifar10_beta0.1_seed2022___server_val_ratio_0_1.out 2>&1 &
```

## svhn / --server_val_ratio 0.001 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_svhn_beta0.1_seed2020___server_val_ratio_0_001.out 2>&1 &
```

## svhn / --server_val_ratio 0.001 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_svhn_beta0.1_seed2021___server_val_ratio_0_001.out 2>&1 &
```

## svhn / --server_val_ratio 0.001 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.001 --log_dir "./outputs/valratio/__server_val_ratio_0.001/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.001_svhn_beta0.1_seed2022___server_val_ratio_0_001.out 2>&1 &
```

## svhn / --server_val_ratio 0.01 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_svhn_beta0.1_seed2020___server_val_ratio_0_01.out 2>&1 &
```

## svhn / --server_val_ratio 0.01 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_svhn_beta0.1_seed2021___server_val_ratio_0_01.out 2>&1 &
```

## svhn / --server_val_ratio 0.01 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.01 --log_dir "./outputs/valratio/__server_val_ratio_0.01/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.01_svhn_beta0.1_seed2022___server_val_ratio_0_01.out 2>&1 &
```

## svhn / --server_val_ratio 0.05 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_svhn_beta0.1_seed2020___server_val_ratio_0_05.out 2>&1 &
```

## svhn / --server_val_ratio 0.05 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_svhn_beta0.1_seed2021___server_val_ratio_0_05.out 2>&1 &
```

## svhn / --server_val_ratio 0.05 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.05 --log_dir "./outputs/valratio/__server_val_ratio_0.05/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.05_svhn_beta0.1_seed2022___server_val_ratio_0_05.out 2>&1 &
```

## svhn / --server_val_ratio 0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_svhn_beta0.1_seed2020___server_val_ratio_0_1.out 2>&1 &
```

## svhn / --server_val_ratio 0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_svhn_beta0.1_seed2021___server_val_ratio_0_1.out 2>&1 &
```

## svhn / --server_val_ratio 0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --server_val_ratio 0.1 --log_dir "./outputs/valratio/__server_val_ratio_0.1/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/valratio___server_val_ratio_0.1_svhn_beta0.1_seed2022___server_val_ratio_0_1.out 2>&1 &
```
