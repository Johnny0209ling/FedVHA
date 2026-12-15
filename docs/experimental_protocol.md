# Experimental Protocol

Use MNIST/LeNet, CIFAR-10/VGG16 and SVHN/VGG16 with K=100, C=0.1, E=5, T=300, B=50 and lr=0.01. Main experiments span beta {0.1,0.5,1.0} and seeds {2020,2021,2022}. Record reference holdout mode: ratios differ from the default 200-per-class setup.

Within-round sampling is uniform without replacement via `random.sample`; clients may repeat across rounds. Defaults select ten. Client torch seeds are `seed + round * K + client_id`. Partition RNGs and loader generators are also seeded. Cross-platform bitwise determinism is not guaranteed.

Official train/test splits are retained, with no cross-validation. Reference indices are removed before client partitioning. Per-class Dirichlet allocation masks clients at average size and retries until minimum client size is met.

Reference accuracy selects checkpoints. Test evaluation does not drive backward, early stopping or checkpoint selection. Hyperparameter choices outside the executable loop cannot be established from code alone.

Use per-round testing for metric reporting. Seeds, not rounds, are the experimental units. Sample SD is not a significance test; no automatic significance claim is made.

Holdout changes also change client data. For profiling, use identical hardware, settings, warm-up and boundaries. Check `selected_clients` before claiming matching sequences. Never share a profiling GPU with other workloads.
