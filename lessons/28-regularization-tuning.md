# Regularization, the learning rate and hyperparameter search

**Why it matters:** once a model can fit the data, the gap between train and validation and the choice of learning rate decide most of the final score.

## Regularizers
- **Weight decay:** `AdamW(weight_decay=...)` (default 0.01). AdamW decouples the decay from the gradient-based update. Plain `Adam(weight_decay=...)` adds an L2 penalty to the gradient instead, which interacts badly with Adam's per-parameter scaling. Common practice skips decay for biases and norm weights.
- **Dropout** (0.1–0.5): zeroes random activations in training; off in `eval()`.
- **Label smoothing:** `CrossEntropyLoss(label_smoothing=0.1)` softens the targets, which curbs overconfidence.
- **Data augmentation:** random transforms on training inputs only; often the strongest regularizer for images.
- **Early stopping:** keep the best-validation checkpoint.
- **More data** beats every regularizer.

Compare regularizers by the **train/val gap** and the val score, not by train loss.

## The learning rate
- The LR is the most important hyperparameter. Get it within a few × of right before tuning anything else.
- **LR range test:**
  1. Start tiny (1e-7) and multiply the LR every step up to ~1, over a few hundred steps.
  2. Plot the smoothed loss against the LR (log scale).
  3. Pick about **10× below** the LR where the loss is lowest, well before it blows up.
- **Warmup** (ch05) for the first steps, especially with Adam, transformers and big batches.
- **Batch size and LR move together:** doubling the batch with SGD → about double the LR. Retune after changing either.

## Hyperparameter search
- **Random search beats grid search:** a grid spends most trials varying parameters that don't matter; random samples try more distinct values of the ones that do.
- **Sample LR and weight decay on a log scale**: `10 ** uniform(-5, -2)`, not `uniform(1e-5, 1e-2)` (which almost never tries small values).
- **Choose on validation with short runs**, retrain the best config fully, evaluate on test once.
- **Seeds:** compare promising configs over 2–3 seeds.
- **Optuna** adds smarter sampling (TPE) and **pruning** of bad trials early; Ray Tune distributes trials.

## Exam traps
- Weight decay through `Adam(weight_decay=...)` is not AdamW.
- Choosing the LR where the loss is lowest (too high: training sits at the edge of divergence).
- Uniform sampling of an LR range.
- Selecting hyperparameters on the test set.

## Recap
- Regularize by the gap: data, augmentation, weight decay, dropout, label smoothing.
- LR range test → ~10× below the minimum; warmup.
- Random search on log scales, chosen on validation.
