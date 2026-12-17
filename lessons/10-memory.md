# Memory: accumulation, checkpointing and the OOM ladder

**Why it matters:** "CUDA out of memory" is the most common wall in deep learning. There's a fixed order of fixes, from free to expensive.

<div class="dia"><svg viewBox="0 0 640 200" role="img" aria-label="The out-of-memory ladder, from cheapest to most effort: smaller batch plus gradient accumulation, bf16, activation checkpointing, a smaller model or LoRA, sharding across GPUs."><rect class="g" x="20" y="150" width="240" height="34"/><text x="30" y="172">1. smaller batch + accumulation</text><rect class="g" x="80" y="114" width="240" height="34"/><text x="90" y="136">2. bf16 autocast</text><rect class="y" x="140" y="78" width="240" height="34"/><text x="150" y="100" class="ty">3. activation checkpointing</text><rect class="y" x="200" y="42" width="240" height="34"/><text x="210" y="64" class="ty">4. smaller model / LoRA</text><rect class="r" x="260" y="6" width="240" height="34"/><text x="270" y="28">5. shard across GPUs (FSDP)</text></svg></div>

## Gradient accumulation
Run `k` micro-batches, call `backward()` on each, then one `optimizer.step()`. Gradients add up in `.grad`, so the effective batch is `k × micro-batch` with the memory of one micro-batch.
```python
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / k      # scale so the sum is an average
    loss.backward()
    if (i + 1) % k == 0:
        opt.step(); opt.zero_grad(set_to_none=True)
```
- Forgetting `/ k` multiplies the effective LR by `k`.
- **Token-level losses (LLMs):** dividing by `k` is exact only if every micro-batch has the same number of real (non `-100`) tokens. Otherwise sum the per-token losses and divide by the token count of the whole accumulated batch.
- With DDP, wrap the non-final micro-steps in `model.no_sync()` (Distributed lesson).

## Activation checkpointing
Activations saved for backward usually dominate training memory. Checkpointing drops them in the forward pass and **recomputes** them during backward: much less memory for roughly 20–40% more compute.
```python
from torch.utils.checkpoint import checkpoint
x = checkpoint(block, x, use_reentrant=False)
```
Pass `use_reentrant` explicitly: PyTorch recommends `False`, and plans to raise an error when it's omitted.

## What uses memory in training
- **Weights**, **gradients**, **optimizer state** (AdamW keeps two extra tensors per parameter), and **activations** (grow with batch × sequence length).
- Inference needs weights + activations only (+ KV cache for LLMs).

## Memory tools
| Tool | Shows |
|---|---|
| `torch.cuda.max_memory_allocated()` | peak tensor memory |
| `torch.cuda.memory_summary()` | a breakdown |
| `torch.cuda.memory._record_memory_history()` + memory_viz | who allocated what, over time (leaks) |
| `nvidia-smi` | reserved by the caching allocator, not live tensors |

## Classic leak
`total_loss += loss` keeps every step's graph alive. Use `loss.item()` (or `loss.detach()`) for running totals.

## Exam traps
- Accumulation saves memory, not time.
- Activation checkpointing trades compute for memory; it doesn't touch weights or optimizer state.
- `nvidia-smi` shows reserved memory, which stays high after tensors are freed.
- Accumulating `loss` instead of `loss.item()` grows memory every step.

## Recap
- Ladder: accumulation → bf16 → checkpointing → smaller model/LoRA → sharding.
- Divide the loss by `k` (by token count for LLMs).
- Measure peaks with `max_memory_allocated`.
