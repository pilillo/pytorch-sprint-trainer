# Views, copies and shape operations

**Why it matters:** a view shares memory with its base, so writing into it changes the original. And `view` used as a transpose gives right shapes with garbage contents.

<div class="dia"><svg viewBox="0 0 640 160" role="img" aria-label="One block of memory with two tensors pointing at it: the base x and a view v = x.transpose(0, 1). A clone points at its own separate memory."><rect class="y" x="220" y="60" width="200" height="44"/><text x="262" y="88" class="ty">memory (storage)</text><rect class="b" x="20" y="20" width="150" height="36"/><text x="65" y="44">x (base)</text><rect class="b" x="20" y="100" width="150" height="36"/><text x="30" y="124">v = x.transpose(0,1)</text><line class="ln" x1="170" y1="38" x2="220" y2="72"/><line class="ln" x1="170" y1="118" x2="220" y2="92"/><rect class="g" x="470" y="20" width="150" height="36"/><text x="490" y="44">c = x.clone()</text><rect class="o" x="470" y="80" width="150" height="44"/><text x="490" y="107" class="m">its own memory</text><line class="ln" x1="545" y1="56" x2="545" y2="80"/></svg></div>

## Views share memory
A **view** is a new tensor object that reads the same data with different shape or strides. No data moves. These return views:
- basic slicing and indexing: `x[0, 2:]`, `x[:, ::2]`
- `view`, `transpose`, `permute`, `mT`, `expand`, `squeeze`, `unsqueeze`, `unflatten`, `narrow`
- `split`, `chunk`, `unbind`, `detach`

**Advanced indexing returns a copy**: a boolean mask `x[mask]` or an index tensor `x[idx]`. Assigning through either (`x[mask] = 0`) is still in-place.

To get independent data, call `.clone()`.

## view vs reshape vs contiguous
- `view` never copies, so it needs compatible memory. After a `transpose` it usually fails with a "view size is not compatible" error.
- `reshape` returns a view **when possible**, otherwise a copy. Don't write code that depends on which.
- `contiguous()` returns the tensor itself if it is already contiguous, otherwise a contiguous copy.

**`view` is not a transpose.** For `x` of shape `(B, T, C)`, `x.view(B, C, T)` has the right shape but scrambles the values. To swap dims, use `x.transpose(1, 2)` or `permute(0, 2, 1)`.

## Shape cheat sheet
| Want | Use |
|---|---|
| add a dim | `x.unsqueeze(0)`, `x[None]` |
| drop size-1 dims | `x.squeeze(-1)` |
| reorder dims | `x.permute(0, 2, 1)`, `x.transpose(1, 2)`, `x.mT` |
| merge / split dims | `x.flatten(1)`, `x.view(B, -1)`, `x.unflatten(1, (H, W))` |
| join on an **existing** dim | `torch.cat([a, b], dim=0)` |
| join on a **new** dim | `torch.stack([a, b], dim=0)` |
| pick one value per row | `x.gather(1, idx)` |
| choose elementwise | `torch.where(cond, a, b)` |
| general contraction | `torch.einsum("bij,bjk->bik", a, b)` |

Two `(3, 4)` tensors: `cat` on dim 0 gives `(6, 4)`; `stack` on dim 0 gives `(2, 3, 4)`.

## In-place ops and NumPy
- A trailing underscore means in-place: `x.add_(1)`, `x.zero_()`. Avoid them on tensors autograd still needs.
- `torch.from_numpy(a)` and `t.numpy()` **share memory** (CPU only): modifying one modifies the other. `torch.tensor(a)` copies.

## Exam traps
- `x[mask]` is a copy, `x[1:]` is a view.
- `view(B, C, T)` on a `(B, T, C)` tensor is not a transpose.
- `flatten(1)` keeps the batch dim; `view(-1)` merges it away.
- `torch.from_numpy` doesn't copy.

## Recap
- Views share storage; `.clone()` makes an independent copy.
- `reshape` may copy, `view` never does.
- `cat` joins on an existing dim, `stack` adds one.
