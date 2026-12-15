# Server Profiling

Use an exclusive GPU. Do not run concurrent profiling or training jobs on that GPU. Only FedVHA is included. Compare external methods only with matched configuration, hardware, warm-up and measurement boundaries, and verify selected_clients before claiming identical sequences.

This command uses SVHN + VGG16, beta=0.1, seed=2022, K=100, C=0.1, E=5, T=300, B=50. The balanced reference set uses the default 200 samples per class. No ratio override is present.

```bash
mkdir -p nohup_logs
```

```bash
nohup python -u main.py --algorithm fedvha --dataset svhn --model VGG16 --K 100 --C 0.1 --E 5 --r 300 --B 50 --lr 0.01 --beta 0.1 --seed 2022 --data_root "./data" --profile_server --profile_warmup_rounds 5 --log_dir "./outputs/profile/seed_2022/svhn_vgg16_beta=0.1" > nohup_logs/profile_svhn_beta0.1_seed2022___profile_server___profile_warmup_rounds_5.out 2>&1 &
```

```bash
python -m analysis.analyze_profiles --input-dir ./outputs/profile --output-dir ./outputs/profile_analysis
```


CPU smoke checks use zero GPU-memory values and cannot validate CUDA synchronization or memory accuracy.
