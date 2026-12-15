# Ablations

Run from the repository root. Create nohup_logs first. Commands cover representative CIFAR-10 and SVHN settings; the same flags work for MNIST + LeNet. Outputs are separated by configuration and seed. All comments and generated filenames are English.

```bash
mkdir -p nohup_logs
```

The no_validation_feedback variant still uses reference data and computes feedback; it disables the learned aggregation mechanism, not all reference computation. See docs/implementation_notes.md.

## cifar10 / --hn_ablation full / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_cifar10_beta0.1_seed2020___hn_ablation_full.out 2>&1 &
```

## cifar10 / --hn_ablation full / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_cifar10_beta0.1_seed2021___hn_ablation_full.out 2>&1 &
```

## cifar10 / --hn_ablation full / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_cifar10_beta0.1_seed2022___hn_ablation_full.out 2>&1 &
```

## cifar10 / --hn_ablation no_static / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_cifar10_beta0.1_seed2020___hn_ablation_no_static.out 2>&1 &
```

## cifar10 / --hn_ablation no_static / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_cifar10_beta0.1_seed2021___hn_ablation_no_static.out 2>&1 &
```

## cifar10 / --hn_ablation no_static / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_cifar10_beta0.1_seed2022___hn_ablation_no_static.out 2>&1 &
```

## cifar10 / --hn_ablation no_dynamic / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_cifar10_beta0.1_seed2020___hn_ablation_no_dynamic.out 2>&1 &
```

## cifar10 / --hn_ablation no_dynamic / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_cifar10_beta0.1_seed2021___hn_ablation_no_dynamic.out 2>&1 &
```

## cifar10 / --hn_ablation no_dynamic / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_cifar10_beta0.1_seed2022___hn_ablation_no_dynamic.out 2>&1 &
```

## cifar10 / --hn_ablation no_regularization / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_cifar10_beta0.1_seed2020___hn_ablation_no_regularization.out 2>&1 &
```

## cifar10 / --hn_ablation no_regularization / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_cifar10_beta0.1_seed2021___hn_ablation_no_regularization.out 2>&1 &
```

## cifar10 / --hn_ablation no_regularization / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_cifar10_beta0.1_seed2022___hn_ablation_no_regularization.out 2>&1 &
```

## cifar10 / --hn_ablation no_validation_feedback / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_cifar10_beta0.1_seed2020___hn_ablation_no_validation_feedback.out 2>&1 &
```

## cifar10 / --hn_ablation no_validation_feedback / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_cifar10_beta0.1_seed2021___hn_ablation_no_validation_feedback.out 2>&1 &
```

## cifar10 / --hn_ablation no_validation_feedback / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_cifar10_beta0.1_seed2022___hn_ablation_no_validation_feedback.out 2>&1 &
```

## cifar10 / --hn_ablation client_embedding / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_cifar10_beta0.1_seed2020___hn_ablation_client_embedding.out 2>&1 &
```

## cifar10 / --hn_ablation client_embedding / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_cifar10_beta0.1_seed2021___hn_ablation_client_embedding.out 2>&1 &
```

## cifar10 / --hn_ablation client_embedding / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_cifar10_beta0.1_seed2022___hn_ablation_client_embedding.out 2>&1 &
```

## cifar10 / --hn_ablation client_scalar / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2020/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_cifar10_beta0.1_seed2020___hn_ablation_client_scalar.out 2>&1 &
```

## cifar10 / --hn_ablation client_scalar / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2021/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_cifar10_beta0.1_seed2021___hn_ablation_client_scalar.out 2>&1 &
```

## cifar10 / --hn_ablation client_scalar / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset cifar10 --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2022/cifar10_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_cifar10_beta0.1_seed2022___hn_ablation_client_scalar.out 2>&1 &
```

## svhn / --hn_ablation full / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_svhn_beta0.1_seed2020___hn_ablation_full.out 2>&1 &
```

## svhn / --hn_ablation full / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_svhn_beta0.1_seed2021___hn_ablation_full.out 2>&1 &
```

## svhn / --hn_ablation full / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation full --log_dir "./outputs/ablations/__hn_ablation_full/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_full_svhn_beta0.1_seed2022___hn_ablation_full.out 2>&1 &
```

## svhn / --hn_ablation no_static / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_svhn_beta0.1_seed2020___hn_ablation_no_static.out 2>&1 &
```

## svhn / --hn_ablation no_static / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_svhn_beta0.1_seed2021___hn_ablation_no_static.out 2>&1 &
```

## svhn / --hn_ablation no_static / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_static --log_dir "./outputs/ablations/__hn_ablation_no_static/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_static_svhn_beta0.1_seed2022___hn_ablation_no_static.out 2>&1 &
```

## svhn / --hn_ablation no_dynamic / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_svhn_beta0.1_seed2020___hn_ablation_no_dynamic.out 2>&1 &
```

## svhn / --hn_ablation no_dynamic / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_svhn_beta0.1_seed2021___hn_ablation_no_dynamic.out 2>&1 &
```

## svhn / --hn_ablation no_dynamic / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_dynamic --log_dir "./outputs/ablations/__hn_ablation_no_dynamic/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_dynamic_svhn_beta0.1_seed2022___hn_ablation_no_dynamic.out 2>&1 &
```

## svhn / --hn_ablation no_regularization / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_svhn_beta0.1_seed2020___hn_ablation_no_regularization.out 2>&1 &
```

## svhn / --hn_ablation no_regularization / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_svhn_beta0.1_seed2021___hn_ablation_no_regularization.out 2>&1 &
```

## svhn / --hn_ablation no_regularization / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_regularization --log_dir "./outputs/ablations/__hn_ablation_no_regularization/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_regularization_svhn_beta0.1_seed2022___hn_ablation_no_regularization.out 2>&1 &
```

## svhn / --hn_ablation no_validation_feedback / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_svhn_beta0.1_seed2020___hn_ablation_no_validation_feedback.out 2>&1 &
```

## svhn / --hn_ablation no_validation_feedback / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_svhn_beta0.1_seed2021___hn_ablation_no_validation_feedback.out 2>&1 &
```

## svhn / --hn_ablation no_validation_feedback / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation no_validation_feedback --log_dir "./outputs/ablations/__hn_ablation_no_validation_feedback/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_no_validation_feedback_svhn_beta0.1_seed2022___hn_ablation_no_validation_feedback.out 2>&1 &
```

## svhn / --hn_ablation client_embedding / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_svhn_beta0.1_seed2020___hn_ablation_client_embedding.out 2>&1 &
```

## svhn / --hn_ablation client_embedding / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_svhn_beta0.1_seed2021___hn_ablation_client_embedding.out 2>&1 &
```

## svhn / --hn_ablation client_embedding / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation client_embedding --log_dir "./outputs/ablations/__hn_ablation_client_embedding/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_embedding_svhn_beta0.1_seed2022___hn_ablation_client_embedding.out 2>&1 &
```

## svhn / --hn_ablation client_scalar / seed=2020

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2020 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2020/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_svhn_beta0.1_seed2020___hn_ablation_client_scalar.out 2>&1 &
```

## svhn / --hn_ablation client_scalar / seed=2021

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2021 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2021/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_svhn_beta0.1_seed2021___hn_ablation_client_scalar.out 2>&1 &
```

## svhn / --hn_ablation client_scalar / seed=2022

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --hn_ablation client_scalar --log_dir "./outputs/ablations/__hn_ablation_client_scalar/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/ablations___hn_ablation_client_scalar_svhn_beta0.1_seed2022___hn_ablation_client_scalar.out 2>&1 &
```
