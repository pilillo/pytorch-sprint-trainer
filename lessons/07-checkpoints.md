# Checkpoints, resuming and training hygiene

**Why it matters:** a run that can't resume loses hours when a machine dies, and a run that wasn't sanity-checked can burn a day training a bug.

## What to save
| You want to… | Save |
|---|---|
| use the weights later | `model.state_dict()` |
| **resume training** | model + optimizer + scheduler state dicts, epoch, best metric (and the scaler, if fp16) |
| deploy without your Python class | `torch.export` (Deployment lesson) |

```python
torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "epoch": epoch, "best": best}, "ckpt.pt")

ckpt = torch.load("ckpt.pt", map_location=device)
model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"]); sched.load_state_dict(ckpt["sched"])
start_epoch = ckpt["epoch"] + 1
```

Without the optimizer state, AdamW restarts its moment estimates and the loss jumps on resume.

## Loading safely
- `torch.load` defaults to `weights_only=True`: the unpickler only allows tensors, primitive types and a few safe containers, so a file can't run arbitrary code.
- Pass `weights_only=False` **only for files you trust**: a full pickle can execute code.
- `map_location=device` loads a GPU checkpoint on a CPU-only machine (or another GPU).

## Resume with the same config
Schedulers store their state. `OneCycleLR` knows its total length, so resuming with a different `--epochs` fails or misbehaves. Keep the config in the checkpoint and reuse it.

## Must-haves before a long run
- **Seed everything** (Python, NumPy, torch). Full determinism also needs deterministic kernels, at some speed cost.
- **Overfit one batch.** Train on a single batch: the loss should go to ~0. If it can't, the bug is in the model or loss, not the data.
- **Check the initial loss.** With C balanced classes and a fresh model it should be about `ln(C)`: 2.30 for 10 classes.
- **Track validation metrics,** not just training loss, and log them somewhere you can plot (TensorBoard, W&B, MLflow).
- **Keep the best checkpoint** by validation metric, and stop early when it stops improving.
- **Run on a tiny subset first** (the repo's `SMOKE=1` mode).

## Exam traps
- Saving only the model is enough to deploy, not to resume.
- `weights_only=False` on a downloaded file is a code-execution risk.
- Initial loss far above `ln(C)` means a bug in init, labels or the loss.
- Train loss going down tells you nothing about overfitting.

## Recap
- Resume = model + optimizer + scheduler + epoch + config.
- `torch.load(..., map_location=device)`, `weights_only=True` by default.
- Overfit one batch and check `ln(C)` before the long run.
