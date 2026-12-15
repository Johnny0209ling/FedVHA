# Main Experiments

Run from the repository root on Linux with nohup available. Create the console-log directory first. These commands intentionally retain all main-training defaults and the 200-per-class balanced reference set. Change --data_root for your machine. Schedule jobs according to available GPU memory; do not launch the whole list blindly.

```bash
mkdir -p nohup_logs
```

## mnist / beta=0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/mnist_lenet_beta=0.1" > nohup_logs/main_mnist_beta0.1_seed2020.out 2>&1 &
```

## mnist / beta=0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/mnist_lenet_beta=0.1" > nohup_logs/main_mnist_beta0.1_seed2021.out 2>&1 &
```

## mnist / beta=0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/mnist_lenet_beta=0.1" > nohup_logs/main_mnist_beta0.1_seed2022.out 2>&1 &
```

## mnist / beta=0.5 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/mnist_lenet_beta=0.5" > nohup_logs/main_mnist_beta0.5_seed2020.out 2>&1 &
```

## mnist / beta=0.5 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/mnist_lenet_beta=0.5" > nohup_logs/main_mnist_beta0.5_seed2021.out 2>&1 &
```

## mnist / beta=0.5 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/mnist_lenet_beta=0.5" > nohup_logs/main_mnist_beta0.5_seed2022.out 2>&1 &
```

## mnist / beta=1.0 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/mnist_lenet_beta=1.0" > nohup_logs/main_mnist_beta1.0_seed2020.out 2>&1 &
```

## mnist / beta=1.0 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/mnist_lenet_beta=1.0" > nohup_logs/main_mnist_beta1.0_seed2021.out 2>&1 &
```

## mnist / beta=1.0 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset mnist --model LeNet --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/mnist_lenet_beta=1.0" > nohup_logs/main_mnist_beta1.0_seed2022.out 2>&1 &
```

## cifar10 / beta=0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/main_cifar10_beta0.1_seed2020.out 2>&1 &
```

## cifar10 / beta=0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/main_cifar10_beta0.1_seed2021.out 2>&1 &
```

## cifar10 / beta=0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/main_cifar10_beta0.1_seed2022.out 2>&1 &
```

## cifar10 / beta=0.5 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/cifar10_vgg16_beta=0.5" > nohup_logs/main_cifar10_beta0.5_seed2020.out 2>&1 &
```

## cifar10 / beta=0.5 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/cifar10_vgg16_beta=0.5" > nohup_logs/main_cifar10_beta0.5_seed2021.out 2>&1 &
```

## cifar10 / beta=0.5 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/cifar10_vgg16_beta=0.5" > nohup_logs/main_cifar10_beta0.5_seed2022.out 2>&1 &
```

## cifar10 / beta=1.0 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/cifar10_vgg16_beta=1.0" > nohup_logs/main_cifar10_beta1.0_seed2020.out 2>&1 &
```

## cifar10 / beta=1.0 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/cifar10_vgg16_beta=1.0" > nohup_logs/main_cifar10_beta1.0_seed2021.out 2>&1 &
```

## cifar10 / beta=1.0 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/cifar10_vgg16_beta=1.0" > nohup_logs/main_cifar10_beta1.0_seed2022.out 2>&1 &
```

## svhn / beta=0.1 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/main_svhn_beta0.1_seed2020.out 2>&1 &
```

## svhn / beta=0.1 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/main_svhn_beta0.1_seed2021.out 2>&1 &
```

## svhn / beta=0.1 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/main_svhn_beta0.1_seed2022.out 2>&1 &
```

## svhn / beta=0.5 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/svhn_vgg16_beta=0.5" > nohup_logs/main_svhn_beta0.5_seed2020.out 2>&1 &
```

## svhn / beta=0.5 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/svhn_vgg16_beta=0.5" > nohup_logs/main_svhn_beta0.5_seed2021.out 2>&1 &
```

## svhn / beta=0.5 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.5 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/svhn_vgg16_beta=0.5" > nohup_logs/main_svhn_beta0.5_seed2022.out 2>&1 &
```

## svhn / beta=1.0 / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2020 --data_root "./data" --log_dir "./outputs/main/seed_2020/svhn_vgg16_beta=1.0" > nohup_logs/main_svhn_beta1.0_seed2020.out 2>&1 &
```

## svhn / beta=1.0 / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2021 --data_root "./data" --log_dir "./outputs/main/seed_2021/svhn_vgg16_beta=1.0" > nohup_logs/main_svhn_beta1.0_seed2021.out 2>&1 &
```

## svhn / beta=1.0 / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 1.0 --seed 2022 --data_root "./data" --log_dir "./outputs/main/seed_2022/svhn_vgg16_beta=1.0" > nohup_logs/main_svhn_beta1.0_seed2022.out 2>&1 &
```
