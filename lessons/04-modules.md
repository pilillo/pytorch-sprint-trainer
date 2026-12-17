# nn.Module: parameters, buffers, train and eval

**Why it matters:** a layer that isn't registered never trains and never gets saved, and a model left in `train()` mode at evaluation gives random-looking scores.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="An nn.Module holds parameters (with gradients), buffers (state without gradients, saved and moved with the model) and submodules. A plain Python list of layers is not registered."><rect class="b" x="20" y="20" width="600" height="130"/><text x="35" y="42">nn.Module</text><rect class="g" x="40" y="60" width="170" height="70"/><text x="60" y="88">parameters</text><text x="60" y="110" class="m">trained, in state_dict</text><rect class="y" x="230" y="60" width="170" height="70"/><text x="250" y="88" class="ty">buffers</text><text x="250" y="110" class="ty">no grad, in state_dict</text><rect class="b" x="420" y="60" width="180" height="32"/><text x="435" y="81">submodules</text><rect class="r" x="420" y="98" width="180" height="32"/><text x="435" y="119">plain list: lost</text></svg></div>

## Defining a model
Subclass `nn.Module`, create layers in `__init__`, write the computation in `forward`. Call `model(x)`, not `model.forward(x)`: calling the module runs its hooks.

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(784, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 10))
    def forward(self, x):
        return self.body(x)            # logits
```

## What gets tracked
- Attributes assigned as `self.x = nn.Something(...)` or `nn.Parameter(...)` are registered automatically.
- A **plain Python `list` or `dict` of layers is not registered**: its weights are missing from `parameters()`, so the optimizer never updates them, `.to(device)` doesn't move them and `state_dict` doesn't save them. Use `nn.ModuleList` / `nn.ModuleDict`.
- **Buffers** (`self.register_buffer("mask", t)`) are state without gradients: BatchNorm running stats, causal masks. They move with `.to()` and are saved in `state_dict` by default. `persistent=False` keeps one out of `state_dict`.

## train() and eval()
`model.train()` and `model.eval()` switch the behaviour of **Dropout** and **BatchNorm** (dropout off and running stats used in eval). `eval()` is the same as `train(False)`.

They do **not** turn off gradients. For evaluation, combine them:
```python
model.eval()
with torch.inference_mode():
    preds = model(x)
```

## Moving, saving, inspecting
- `module.to(device)` moves the module **in place** (it also returns it). Tensors differ: `t.to(...)` returns a new tensor.
- Save `model.state_dict()` (an ordered dict of name → tensor), not the pickled model object.
- Inspect with `named_parameters()`, `named_modules()`. Custom init: `model.apply(fn)`.
- **Freezing:** `p.requires_grad_(False)` on those params, and give the optimizer only the trainable ones.

## nn vs functional
`torch.nn.functional` (`F`) has the stateless versions: `F.relu`, `F.cross_entropy`. Layers with weights (`nn.Linear`, `nn.Conv2d`) live in `nn`.

Layers you'll use 90% of the time: `Linear, Conv2d, Embedding, LayerNorm, BatchNorm2d, Dropout, ReLU/GELU/SiLU, MultiheadAttention, Sequential, ModuleList`.

## Exam traps
- `self.layers = [nn.Linear(...) for _ in range(4)]` creates untrained, unsaved layers.
- `eval()` doesn't disable autograd.
- `model.to(device)` needs no reassignment; `x.to(device)` does.
- Buffers are in `state_dict`; non-persistent buffers are not.

## Recap
- Register layers as attributes or in `ModuleList`/`ModuleDict`.
- Buffers: state that moves and saves but doesn't train.
- `eval()` + `inference_mode()` for evaluation.
