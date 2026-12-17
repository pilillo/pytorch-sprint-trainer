# The training loop, losses and optimizers

**Why it matters:** PyTorch has no `.fit()`. You write the loop yourself, and once you've seen it, it's the same everywhere, including inside Hugging Face's `Trainer`.

<div class="dia"><svg viewBox="0 0 640 140" role="img" aria-label="One training step as a cycle: forward to get the loss, zero_grad, backward, optimizer step, scheduler step, then the next batch."><rect class="b" x="10" y="45" width="100" height="44"/><text x="25" y="72">forward</text><rect class="b" x="130" y="45" width="110" height="44"/><text x="142" y="72">zero_grad</text><rect class="y" x="260" y="45" width="100" height="44"/><text x="272" y="72" class="ty">backward</text><rect class="b" x="380" y="45" width="110" height="44"/><text x="390" y="72">opt.step()</text><rect class="b" x="510" y="45" width="120" height="44"/><text x="518" y="72">sched.step()</text><line class="ln" x1="110" y1="67" x2="130" y2="67"/><line class="ln" x1="240" y1="67" x2="260" y2="67"/><line class="ln" x1="360" y1="67" x2="380" y2="67"/><line class="ln" x1="490" y1="67" x2="510" y2="67"/><text x="10" y="125" class="m">then model.eval() + inference_mode() for validation, and back to model.train()</text></svg></div>

## Anatomy
```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)          # 1. forward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                      # 2. backward
        optimizer.step()                     # 3. update
        scheduler.step()                     # 4. per step (or per epoch)
    model.eval()
    with torch.inference_mode():             # 5. evaluate
        ...
```

## Choosing output layer and loss
| Task | Output layer | Loss | Targets |
|---|---|---|---|
| multi-class | `Linear(d, C)`, **raw logits** | `nn.CrossEntropyLoss` | `int64` class ids, shape `(B,)` |
| binary / multi-label | `Linear(d, 1 or K)` | `nn.BCEWithLogitsLoss` | `float` 0/1 |
| regression | `Linear(d, 1)` | `nn.MSELoss` / `nn.HuberLoss` | `float`, same shape as output |

- `CrossEntropyLoss` expects **unnormalized logits**: it applies log-softmax itself. A softmax before it squashes the gradients and training crawls.
- Its `ignore_index` defaults to **-100**: targets with that value are skipped. That's how LLM prompts get masked.
- `BCEWithLogitsLoss` combines a sigmoid and BCE in one class, which is **more numerically stable** than `sigmoid` + `BCELoss`. `pos_weight` handles positive/negative imbalance.

## Optimizers and schedules
- **AdamW** with `lr` 1e-3…3e-4 and `weight_decay` 0.01–0.1 is the default choice. `SGD(momentum=0.9)` for classic CNNs.
- **Schedule:** linear warmup, then cosine decay (`OneCycleLR` or `LambdaLR`). Log the LR.
- `OneCycleLR` is stepped **every batch**: give it `total_steps = epochs * len(loader)`. Stepping it per epoch leaves the LR stuck in warmup.
- **Gradient clipping:** `clip_grad_norm_(model.parameters(), 1.0)` between `backward()` and `step()`. It returns the total norm, which is worth logging.

## Order matters
- `zero_grad` before `backward` (or after `step`), never between `backward` and `step`.
- `optimizer.step()` before `scheduler.step()`.
- Clip after `backward`, before `step`.

## Exam traps
- Softmax before `CrossEntropyLoss`: no error, slow and worse training.
- Class-id targets are `int64` of shape `(B,)`. Float targets are read as class probabilities of shape `(B, C)`.
- `BCEWithLogitsLoss` takes logits; `BCELoss` takes probabilities.
- `eval()` without `inference_mode()`/`no_grad()` still builds graphs.

## Recap
- forward → zero_grad → backward → (clip) → step → scheduler.
- Logits into `CrossEntropyLoss` / `BCEWithLogitsLoss`.
- AdamW + warmup/cosine is the safe default.
