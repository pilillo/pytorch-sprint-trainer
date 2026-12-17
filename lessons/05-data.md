# Dataset and DataLoader

**Why it matters:** a slow loader leaves the GPU idle, and a wrong loader setting (shuffling validation, sharing seeds) quietly changes your results.

<div class="dia"><svg viewBox="0 0 640 160" role="img" aria-label="Pipeline: a Dataset returns sample i; a sampler picks the indices; worker processes call the dataset in parallel; collate_fn stacks samples into a batch; the batch goes to the GPU."><rect class="b" x="20" y="55" width="110" height="44"/><text x="40" y="82">Dataset[i]</text><rect class="b" x="150" y="10" width="110" height="36"/><text x="170" y="34">sampler</text><rect class="y" x="150" y="55" width="110" height="44"/><text x="165" y="82" class="ty">workers ×N</text><rect class="b" x="285" y="55" width="120" height="44"/><text x="300" y="82">collate_fn</text><rect class="b" x="430" y="55" width="80" height="44"/><text x="450" y="82">batch</text><rect class="g" x="535" y="55" width="85" height="44"/><text x="555" y="82">GPU</text><line class="ln" x1="205" y1="46" x2="205" y2="55"/><line class="ln" x1="130" y1="77" x2="150" y2="77"/><line class="ln" x1="260" y1="77" x2="285" y2="77"/><line class="ln" x1="405" y1="77" x2="430" y2="77"/><line class="ln" x1="510" y1="77" x2="535" y2="77"/><text x="20" y="140" class="m">pin_memory=True + .to(device, non_blocking=True) for faster copies</text></svg></div>

## Two kinds of Dataset
- **Map-style:** implement `__len__` and `__getitem__(i)`, returning tensors or tuples/dicts of tensors. For data already in memory, `TensorDataset(x, y)` is enough.
- **Iterable-style:** implement `__iter__`, for streams or data too big to index. With several workers, **each worker must read its own shard** (use `get_worker_info()`), or every worker yields the same data.

## collate_fn
Turns a list of samples into a batch. The default stacks tensors, which fails for variable-length items. Override it to pad (text, sequences).

## DataLoader settings
| Setting | Default | Typical for GPU training |
|---|---|---|
| `batch_size` | 1 | 32–256 |
| `shuffle` | False | `True` for training only |
| `num_workers` | 0 (load in the main process) | 4–8 |
| `pin_memory` | False | `True`, with `.to(device, non_blocking=True)` |
| `drop_last` | False | `True` when every batch must be full size |
| `persistent_workers` | False | `True` to keep workers between epochs |

## Workers are processes
- The dataset is sent to each worker, so it must be **picklable** (no open lambdas or live DB handles).
- Scripts need `if __name__ == "__main__":` on platforms that start workers with spawn/forkserver (macOS, Windows, and Linux from Python 3.14).
- Each worker gets its own RNG seed. For reproducible shuffling, pass `generator=torch.Generator().manual_seed(0)` to the loader.

## Splits, imbalance, transforms
- `random_split(ds, [0.9, 0.1])` makes train/val splits.
- `WeightedRandomSampler` oversamples rare classes. A sampler replaces shuffling, so don't also pass `shuffle=True`.
- Do CPU work (decode, augment) in the dataset/workers. Batch-level work can go on the GPU.

## Is the loader the bottleneck?
GPU utilization (`nvidia-smi`) is low, and step time doesn't drop when you shrink the model? Then it's the loader. Raise `num_workers`, cache decoded data, or move augmentation to the GPU.

## Exam traps
- `num_workers` defaults to 0: everything loads in the main process.
- An iterable dataset with 4 workers and no sharding yields each sample 4 times.
- `shuffle=True` together with a sampler is an error.
- Validation loaders don't shuffle.

## Recap
- Map-style: `__len__` + `__getitem__`; iterable-style: `__iter__` + sharding.
- Workers + `pin_memory` + `non_blocking` keep the GPU fed.
- `collate_fn` for padding; samplers for imbalance.
