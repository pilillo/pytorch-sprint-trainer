# Silent bugs and debugging habits

**Why it matters:** the worst bugs raise no error. The model trains, the loss moves, and the results are just worse, or too good to be true.

## Silent bugs
| Symptom | Cause | Fix |
|---|---|---|
| regression loss plateaus high | `pred (B,1)` vs `target (B,)` broadcasts to `(B,B)` | `pred.squeeze(-1)`; read the `UserWarning` |
| classifier learns slowly, loss stuck | `softmax` before `cross_entropy` | pass raw logits |
| probabilities don't sum to 1 per sample | `softmax(dim=0)` | `dim=-1` (the class dim) |
| right shapes, garbage results | `x.view(B, C, T)` used as a transpose | `x.transpose(1, 2)` |
| frozen backbone still drifts | BatchNorm running stats update in `train()` | frozen BN in `eval()` |
| noisy results with tiny batches | BatchNorm with batch size 1–4 | bigger batch, `GroupNorm`/`LayerNorm`, or freeze BN |
| val score suspiciously good | **leakage** | fit preprocessing on train only; dedupe; split by time/group |
| fine-tuned LLM never stops | pad = EOS masked out of the labels | LLM fine-tuning lesson |
| fine-tuned LLM answers oddly | prompt format at inference ≠ training | same `apply_chat_template` everywhere |

## Leakage, three ways
- **Preprocessing fit on all data:** the mean/std or vocabulary saw the validation set.
- **Duplicates across splits:** the same image or text in train and val.
- **Random split of grouped or time data:** future rows in training, or one patient's scans on both sides. Split by time or by group.

## Five debugging habits
1. **Overfit a single batch.** The loss should go to ~0. If it can't, the bug is in the model or the loss, not the data.
2. **Check shapes and dtypes at every stage:** `print(x.shape, x.dtype, x.device)`. Debuggers work too: PyTorch is just Python.
3. **Sanity-check the initial loss:** ≈ `ln(C)` with C balanced classes (≈2.30 for 10, ≈4.61 for 100).
4. **Visualize a batch** of inputs *after* the transforms, with their labels.
5. **Change one thing at a time,** and keep a known-good baseline.

## Why the habits work
- Overfitting one batch removes data size, augmentation and generalization from the problem: only model, loss and optimizer are left.
- A fresh classifier outputs near-uniform probabilities, so its loss is `-ln(1/C) = ln(C)`. Much higher means overconfident wrong outputs (bad init, wrong labels, scaled logits).
- Looking at the transformed batch catches broken normalization, swapped channels and mismatched labels in seconds.

## Exam traps
- A `UserWarning` about target size is a real bug, not noise.
- `softmax(dim=0)` normalizes across the batch.
- Too-good validation is a bug until proven otherwise.
- If one batch can't be overfit, more data won't help.

## Recap
- Silent bugs: broadcasting, softmax placement, view-as-transpose, BN, leakage.
- Overfit one batch; check `ln(C)`; look at the data.
- One change at a time against a baseline.
