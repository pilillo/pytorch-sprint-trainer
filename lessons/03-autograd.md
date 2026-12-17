# Autograd: how gradients get computed

**Why it matters:** every training step depends on it. Forgetting `zero_grad`, calling backward twice or editing a tensor in place are the bugs you'll meet first.

<div class="dia"><svg viewBox="0 0 640 150" role="img" aria-label="Forward pass builds a graph from leaf parameters w and b through operations to a scalar loss. backward walks the graph in reverse and fills w.grad and b.grad."><rect class="y" x="20" y="20" width="90" height="36"/><text x="50" y="44" class="ty">w</text><rect class="y" x="20" y="80" width="90" height="36"/><text x="50" y="104" class="ty">b</text><rect class="b" x="170" y="50" width="120" height="36"/><text x="190" y="74">x @ w + b</text><rect class="b" x="350" y="50" width="100" height="36"/><text x="375" y="74">loss_fn</text><rect class="f" x="510" y="50" width="110" height="36"/><text x="535" y="74" class="m">loss (scalar)</text><line class="ln" x1="110" y1="38" x2="170" y2="62"/><line class="ln" x1="110" y1="98" x2="170" y2="76"/><line class="ln" x1="290" y1="68" x2="350" y2="68"/><line class="ln" x1="450" y1="68" x2="510" y2="68"/><text x="170" y="140" class="m">forward → builds the graph · backward ← fills .grad on the leaves</text></svg></div>

## The graph
Operations on tensors with `requires_grad=True` are recorded in a graph. `loss.backward()` walks it in reverse and **accumulates** gradients into `.grad` of every **leaf** (tensors you created, such as parameters).
- **Dynamic:** the graph is rebuilt on every forward pass, so Python `if` and `for` just work.
- **Needs a scalar:** `backward()` on a non-scalar output needs a `gradient=` argument, or reduce it first with `.sum()` or `.mean()`.
- **Freed after use:** by default the graph is freed after `backward()`. A second backward through it raises `Trying to backward through the graph a second time`. `retain_graph=True` allows it, but it usually hides a bug.
- **Only leaves keep `.grad`.** Intermediate tensors get `.grad = None` unless you call `.retain_grad()` on them.

## Gradients accumulate
`backward()` adds to `.grad`, it doesn't overwrite it. So:
- Call `optimizer.zero_grad()` every step. Its `set_to_none` argument defaults to `True`: grads become `None` instead of zero tensors, which saves memory.
- Accumulation is also a feature: several backward calls before one `step()` simulate a bigger batch (Performance lesson).

## Turning tracking off
| Tool | Use |
|---|---|
| `torch.no_grad()` | evaluation; ops behave as if no input requires grad |
| `torch.inference_mode()` | pure inference; faster, but its tensors can't be used later in autograd |
| `x.detach()` | same data, cut out of the graph (logging, targets, stop-gradient) |

## In-place ops
Autograd saves some tensors for the backward pass. Modifying one in place (`x += 1`, `relu_`, `inplace=True`) raises `...modified by an inplace operation`. Make it out of place.

## Carried state
A tensor kept from the previous step (an RNN hidden state, a running `total_loss += loss`) keeps the old graph alive. That either errors on the next backward or leaks memory. Use `.detach()` on carried state, and `loss.item()` for running totals.

## Advanced
- `torch.autograd.grad(y, x)` returns gradients without touching `.grad`.
- Custom ops: subclass `torch.autograd.Function` with `forward` and `backward`.
- `torch.func` provides JAX-style `grad` and `vmap`.

## Recipe
```python
loss = loss_fn(model(x), y)
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

## Exam traps
- Without `zero_grad`, gradients from every previous step add up.
- `inference_mode` tensors can't be used in computations recorded by autograd later; `no_grad` tensors can.
- `.grad` of an intermediate tensor is `None` by default.
- `total_loss += loss` keeps every step's graph alive.

## Recap
- `backward()` accumulates into `.grad` of leaves.
- `no_grad`/`inference_mode` for eval, `detach()` to cut one tensor out.
- No in-place edits on tensors backward needs.
