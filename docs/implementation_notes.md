# Implementation Notes

## Features

Static inputs contain 11 float32 values: client sample count divided by the entire remaining client pool, followed by ten class proportions. Standardization uses all K clients, population SD and epsilon `1e-8`.

Dynamic inputs contain ten float32 values in this exact order:

1. Last local batch loss.
2. First batch loss minus last batch loss.
3. Whole task-parameter update L2 norm, excluding buffers.
4. Update norm divided by participants' mean norm plus `1e-8`.
5. Client model reference-batch loss.
6. Client model reference-batch accuracy.
7. Global reference loss minus client reference loss.
8. Client reference accuracy minus global reference accuracy.
9. Loss gain EMA.
10. Accuracy gain EMA.

Dynamic standardization uses current participants, population SD and epsilon `1e-8`. EMA updates on participation and initializes from the first gain. Validation feedback is computed by the server on a shared reference batch, not a client-local validation split.

## Network and Gradients

The full hypernetwork is Linear(21,64), ReLU, Linear(64,1): 1,473 trainable parameters, without BatchNorm or Dropout. Task models and hypernetwork use PyTorch constructor initialization without pretrained weights.

Temperature softmax produces weights. Task parameters are `global + sum(weight * detached_client_delta)`. Floating buffers use detached weights; integer buffers use the maximum local value. `functional_call` evaluates the state without loading it. The objective is validation cross-entropy minus weighted entropy plus weighted KL to participant sample fractions.

The full variant executes one backward and one Adam step per round. Client-local graphs are not retained. Only hypernetwork optimizer parameters are stepped. The global state loaded afterward was built before the step; this round's weights and state are not recomputed.

## Ablations

| Variant | Change |
| --- | --- |
| `full` | Static/dynamic features and both regularizers |
| `no_dynamic` | Static features only |
| `no_static` | Dynamic features only |
| `no_regularization` | Both regularization coefficients zero |
| `no_validation_feedback` | No hypernetwork; sample-proportional aggregation |
| `client_embedding` | Learned client embeddings and linear scoring head |
| `client_scalar` | Learned logits initialized from log sample fractions |

`no_validation_feedback` still constructs/reads reference data, evaluates clients, updates EMAs, evaluates the global model and selects checkpoints by reference accuracy. It is **not a no-server-data experiment**. This preserves the historical ablation rather than redefining it.

## Profiling

Prepare covers reference-batch fetch, global evaluation and snapshot preparation. Post-client covers client reference evaluation, CPU snapshot, update norm, gains and EMAs. Aggregate covers features, weights, differentiable aggregation, validation, backward, optimizer step and global loading.

Absolute peak includes tensors resident at phase entry. Incremental peak is relative to each phase's starting allocation; the round keeps the maximum increment. Reserved memory depends on allocator history, including local training. No cache flushing is performed. Full end-of-round reference evaluation is outside measured phases.
