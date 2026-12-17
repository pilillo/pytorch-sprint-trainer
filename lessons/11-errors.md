# Debugging: from error message to fix

**Why it matters:** a dozen error messages cover most PyTorch crashes. Recognize them and each is a one-line fix.

## Shape, dtype and device errors
| Error | Usual cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (AxB and CxD)` | input size into a `Linear` is wrong | print shapes; set `in_features` to B (or `nn.LazyLinear`) |
| `Expected all tensors to be on the same device` | a batch or a new tensor left on the CPU | `.to(device)` on batches; `torch.zeros(..., device=x.device)` |
| `expected scalar type Long but found Float` (CE loss) | class targets are float | `y.long()`, shape `(B,)` |
| `Expected input batch_size (X) to match target batch_size (Y)` | a `view(-1)` merged the batch dim | `x.flatten(1)` |

In `mat1 and mat2 shapes cannot be multiplied (64x4096 and 1024x10)`, the input has 4096 features and the layer expects 1024.

## Autograd errors
| Error | Usual cause | Fix |
|---|---|---|
| `element 0 of tensors does not require grad` | all params frozen, or forward ran under `no_grad`/`inference_mode` | check `requires_grad` and context managers |
| `...modified by an inplace operation` | `+=`, `relu_`, `inplace=True` on a tensor backward needs | make it out of place |
| `Trying to backward through the graph a second time` | state carried from the previous step (RNN hidden, running loss) | `.detach()` the carried state |

## GPU errors
- **`CUDA out of memory`:** batch or sequence too big, or tensors kept alive. Follow the OOM ladder (Memory lesson). Accumulate `loss.item()`, not `loss`.
- **`CUDA error: device-side assert triggered`:** almost always an **index out of range**: a label ≥ `num_classes`, or a token id ≥ the embedding size. GPU errors are reported asynchronously, so the stack trace points at the wrong line. Rerun on CPU, or with `CUDA_LAUNCH_BLOCKING=1`, for the real one.

## Training doesn't work
| Symptom | Usual cause | Fix |
|---|---|---|
| loss is `nan` | LR too high, log(0), fp16 overflow, bad data | lower LR, clip grads, bf16, `torch.autograd.set_detect_anomaly(True)` |
| loss doesn't decrease | missing `zero_grad`/`step`, LR way off, labels shuffled apart from inputs | **overfit one batch** |
| val accuracy random, train fine | forgot `model.eval()`, or different preprocessing | `eval()` and the same normalization |
| results differ run to run | unseeded RNG, nondeterministic kernels | seed everything; deterministic mode |
| slow, GPU at ~30% | data loading, hidden syncs | more workers; remove `.item()`/`print` from the loop; profile |

## Exam traps
- A device-side assert's traceback line is not where the bug is.
- `nan` from step 1 often means bad data or log(0); `nan` after a while often means LR or fp16 overflow.
- `does not require grad` can come from a forgotten `no_grad()` around training code.
- Float class ids of shape `(B,)` fail on dtype. Float targets are accepted only as class probabilities of shape `(B, C)`.

## Recap
- Read the shapes in the message: they tell you the wrong size.
- Device-side assert → index out of range → rerun on CPU.
- Can't learn → overfit one batch first.
