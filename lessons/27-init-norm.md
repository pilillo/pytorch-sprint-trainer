# Diagnosis, initialization and normalization layers

**Why it matters:** when training goes badly, the first question is "underfitting or overfitting?". Then initialization and normalization decide whether a deep net trains at all.

## Underfitting or overfitting?
| Train | Val | Diagnosis | Try |
|---|---|---|---|
| bad | bad | underfitting, or a bug | overfit one batch; bigger model; longer; tune the LR; less regularization |
| good | bad | overfitting | more data; augmentation; weight decay; dropout; early stopping |
| good | good | done | evaluate on test once |

## Initialization
- PyTorch's `nn.Linear` initializes weights from `U(-√k, √k)` with `k = 1/in_features`. Fine for shallow nets.
- In a **deep plain stack**, the activation scale gets multiplied at every layer: too-large weights **explode**, too-small ones **vanish**, and gradients follow.
- **Kaiming (He) init** for ReLU: `nn.init.kaiming_normal_(w, nonlinearity="relu")`, std = √(2 / fan_in). It keeps the scale roughly constant through ReLU layers.
- **Xavier (Glorot) init** for tanh/sigmoid: `nn.init.xavier_uniform_(w)`.
- `nn.init.calculate_gain(nonlinearity)` returns the recommended gain per activation.
- Normalization layers and residual connections make init much less critical.
- Watch per-layer activation and gradient scales with **forward hooks**.

## Normalization layers
| Layer | Statistics over | Train vs eval | Use |
|---|---|---|---|
| `BatchNorm` | the batch, per channel | batch stats in train; running estimates in eval | CNNs with decent batches |
| `LayerNorm` | each sample's features | same in both | transformers, RNNs, MLPs |
| `GroupNorm` | groups of channels, per sample | same in both | CNNs with small batches |
| `RMSNorm` | each sample, no mean | same in both | LLMs |

- BatchNorm keeps **running estimates** of mean and variance during training (default momentum 0.1) and uses them in eval. With batches of 1–4 those estimates get noisy. On easy data it may still work (MNIST at batch 2 did), but it degrades on harder tasks and when train and eval batches differ.
- GroupNorm and LayerNorm use statistics of the input in **both training and evaluation**: no batch dependence, no train/eval gap.
- GroupNorm's `num_channels` must be divisible by `num_groups`.

## Exam traps
- Train and val both bad isn't solved by regularization.
- `N(0, 1)` weights in a 20-layer ReLU net explode.
- BatchNorm's train/eval difference vs LayerNorm's none.
- `GroupNorm(8, 30)` raises an error.

## Recap
- Diagnose with the train/val pair first.
- Kaiming for ReLU, Xavier for tanh; default is fine when shallow.
- BatchNorm for batches; GroupNorm/LayerNorm when batches are small.
