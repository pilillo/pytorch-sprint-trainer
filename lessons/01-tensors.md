# Tensors: shape, dtype, device, broadcasting

**Why it matters:** most PyTorch errors are a mismatch in one of three attributes. If you can read `shape`, `dtype` and `device` at a glance, you fix them in seconds.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="Broadcasting: a tensor of shape (B, C, H, W) is added to one of shape (C, 1, 1). Shapes are aligned from the right; the size-1 dims stretch to H and W and the missing leading dim stretches to B."><text x="20" y="30" class="m">align from the right →</text><rect class="b" x="120" y="45" width="100" height="36"/><text x="160" y="69">B</text><rect class="b" x="230" y="45" width="100" height="36"/><text x="270" y="69">C</text><rect class="b" x="340" y="45" width="100" height="36"/><text x="380" y="69">H</text><rect class="b" x="450" y="45" width="100" height="36"/><text x="490" y="69">W</text><rect class="o" x="120" y="100" width="100" height="36"/><text x="140" y="124" class="m">missing</text><rect class="b" x="230" y="100" width="100" height="36"/><text x="270" y="124">C</text><rect class="y" x="340" y="100" width="100" height="36"/><text x="355" y="124" class="ty">1 → H</text><rect class="y" x="450" y="100" width="100" height="36"/><text x="465" y="124" class="ty">1 → W</text><text x="20" y="69">(B,C,H,W)</text><text x="20" y="124">(C,1,1)</text><text x="120" y="160" class="m">result: (B, C, H, W) — no data is copied</text></svg></div>

## A tensor is an array that can live on a GPU and track gradients
Like a NumPy `ndarray`, plus two extras: a **device** (`cpu`, `cuda`, `mps`) and optional **gradient tracking** (next lesson). Every tensor carries:
- `x.shape`: the size of each dimension, e.g. `(B, C)`.
- `x.dtype`: the element type.
- `x.device`: where the data lives.

When something breaks, print all three: `print(x.shape, x.dtype, x.device)`.

## Default dtypes
- The initial default for floating point is `torch.float32`. Integer tensors made from Python ints are `int64` (`torch.long`).
- **Class labels must be `int64`** for `cross_entropy`. A float label tensor gives `expected scalar type Long but found Float`.
- Training in lower precision (`bfloat16`, `float16`) is done with **autocast** (Performance lesson), not by casting the model by hand.

## Devices: moving copies
- `x.to("cuda")` returns a **new tensor**; `x` itself stays on the CPU. Write `x = x.to(device)`.
- Every operand of one op must be on the same device, or you get `Expected all tensors to be on the same device`.
- Create new tensors where the data is: `torch.zeros(n, device=x.device)`.

## Broadcasting
Shapes are compared starting at the **trailing dimension**. Each pair of sizes must be equal, or one of them is 1, or one of them does not exist. Size-1 and missing dims are stretched without copying data.

| a | b | result |
|---|---|---|
| `(B, C, H, W)` | `(C, 1, 1)` | `(B, C, H, W)` |
| `(B, 3)` | `(3,)` | `(B, 3)` |
| `(B, 1)` | `(B,)` | `(B, B)` ⚠ |
| `(B, 3)` | `(B,)` | error (3 vs B) |

The `(B, 1)` vs `(B,)` row is the classic silent bug: a regression loss on `pred (B,1)` and `target (B,)` compares every prediction with every target.

## Getting values out
- `.item()` for a one-element tensor, `.tolist()` for anything else.
- `.numpy()` works on CPU tensors that don't require grad: `x.detach().cpu().numpy()`.

## Exam traps
- `x.to(device)` alone, without assigning the result, changes nothing.
- A float tensor's default dtype is `float32`, not `float64` (NumPy's default).
- Broadcasting aligns from the **right**, not the left.
- `(B, 1)` and `(B,)` broadcast to `(B, B)` without any error.

## Recap
- Check `shape`, `dtype` and `device` first.
- Labels for classification are `int64`. Floats are `float32` by default.
- Broadcasting: trailing dims equal, 1, or missing.
