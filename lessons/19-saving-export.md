# Saving and exporting models

**Why it matters:** the right format depends on who loads the model — your own code, another team, a C++ server or a phone — and the wrong one is a security risk or a dead end.

## Which format?
| Format | What it holds | Use for |
|---|---|---|
| `torch.save(model.state_dict())` | weights only; needs your Python class | your own training/inference code |
| **safetensors** | weights, no pickle, fast, memory-mappable | sharing weights; the HF default |
| full checkpoint dict | model + optimizer + scheduler + epoch | resuming training |
| **`torch.export` → `.pt2`** | graph + weights, **no Python class needed** | Python serving, AOTInductor, ExecuTorch (mobile) |
| **ONNX** | portable graph | onnxruntime, TensorRT, other languages |
| TorchScript | legacy | don't start new projects with it |

## Loading safely
- `torch.load` defaults to `weights_only=True`: it only unpickles tensors and a small set of safe types, so a file can't run arbitrary code.
- `weights_only=False` only for files you trust.
- **safetensors** avoids pickle completely, which is why model hubs prefer it.

## torch.export
```python
ep = torch.export.export(model.eval(), (example_x,),
                         dynamic_shapes={"x": {0: torch.export.Dim("batch")}})
torch.export.save(ep, "model.pt2")
ep2 = torch.export.load("model.pt2"); y = ep2.module()(x)
```
- It captures **one graph for the example inputs**. Every dimension is fixed unless you mark it dynamic with `dynamic_shapes` (e.g. the batch).
- **Data-dependent Python control flow** (`if x.sum() > 0:`) can't be captured as Python. Rewrite it with `torch.cond`, or keep it outside the model.
- Always **compare against eager**: `torch.testing.assert_close(ep.module()(x), model(x))`.
- **AOTInductor** compiles a `.pt2` into a self-contained library for C++/Python inference.

## torch.export vs torch.compile
- `torch.compile` speeds up a model **inside** your Python program, and falls back to Python on graph breaks.
- `torch.export` produces a **standalone artifact**: one full graph or an error, nothing left to Python.

## Exam traps
- A `state_dict` alone can't be loaded without the model's class.
- Exporting with batch 1 and no `dynamic_shapes` gives a model that only accepts batch 1.
- `torch.load(..., weights_only=False)` on a downloaded file can execute code.
- Export the model in `eval()` mode, or Dropout and BatchNorm are captured in training behaviour.

## Recap
- Own code: `state_dict`. Sharing: safetensors. No Python class: `torch.export`. Other runtimes: ONNX.
- `dynamic_shapes` for variable dims, `torch.cond` for data-dependent branches.
- Check exported outputs against eager.
