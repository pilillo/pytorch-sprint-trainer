# Distributed training: DDP, FSDP and torchrun

**Why it matters:** use DDP when one GPU is too **slow**, and FSDP when the model is too **big**. The bugs (hangs, duplicated data, wrong saves) all come from forgetting that every GPU runs its own process.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="DDP: each of two GPUs holds a full model copy and its own data shard; gradients are all-reduced. FSDP: each GPU holds half of the parameters, gradients and optimizer state; parameters are all-gathered for compute and gradients reduce-scattered."><text x="20" y="25">DDP</text><rect class="g" x="20" y="35" width="130" height="40"/><text x="30" y="60">GPU0: full model</text><rect class="g" x="160" y="35" width="130" height="40"/><text x="170" y="60">GPU1: full model</text><text x="20" y="100" class="m">all-reduce gradients</text><text x="340" y="25">FSDP</text><rect class="y" x="340" y="35" width="130" height="40"/><text x="350" y="60" class="ty">GPU0: shard 1/2</text><rect class="y" x="480" y="35" width="130" height="40"/><text x="490" y="60" class="ty">GPU1: shard 2/2</text><text x="340" y="100" class="m">all-gather params,</text><text x="340" y="118" class="m">reduce-scatter grads</text><text x="20" y="155" class="m">both: one process per GPU, DistributedSampler, rank 0 logs and saves</text></svg></div>

## DDP vs FSDP
| | DDP | FSDP2 (`fully_shard`) |
|---|---|---|
| Each GPU holds | a full model copy | 1/N of params, grads and optimizer state |
| Use when | the model fits on one GPU | it doesn't, or optimizer state is huge |
| Communication | all-reduce gradients | all-gather params, reduce-scatter grads |
| DeepSpeed analogue | ZeRO-0 | ZeRO-3 (`reshard_after_forward=False` ≈ ZeRO-2) |

Bigger still (100B+, very long sequences): add **tensor parallelism** (split matmuls inside a node) and **pipeline parallelism** (split layers into stages). Most fine-tuning never needs this.

## torchrun and the process model
`torchrun --nproc_per_node=N train.py` starts **N processes running the same script**, each with environment variables:
- `RANK`: global rank of this worker.
- `LOCAL_RANK`: rank within this machine — use it to pick the GPU.
- `WORLD_SIZE`: total number of workers.

Every process:
1. `dist.init_process_group("nccl")`, then `torch.cuda.set_device(local_rank)`.
2. Wraps the model: `DDP(model, device_ids=[local_rank])` or `fully_shard`.
3. Uses a `DistributedSampler`, so each rank gets a different slice, and calls **`sampler.set_epoch(epoch)`** at the start of every epoch. Without it, every epoch uses the same order.

Multi-node: run torchrun on every node with `--nnodes`, `--node_rank` and a shared `--rdzv_endpoint`.

## Rank 0 and collectives
- Only **rank 0** logs and saves checkpoints. `dist.barrier()` makes everyone wait; `dist.all_reduce` aggregates metrics.
- Save `model.module.state_dict()` with DDP: the wrapper adds a `module.` prefix to every key.

## Batch size and accumulation
- Effective batch = per-GPU batch × world size (× accumulation steps). Scale the LR accordingly.
- With accumulation, wrap non-final micro-steps in `with model.no_sync():`. Otherwise DDP all-reduces gradients on every micro-batch.

## Gotchas
- `find_unused_parameters=True` only if some parameters get no gradient in a step; it's slower.
- **NCCL hangs** usually mean ranks took different code paths (e.g. a forward only on rank 0): every rank must take part in each collective. Debug with `NCCL_DEBUG=INFO` and `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
- `torchrun --nproc_per_node=1` works on one GPU: handy for testing.
- HF `accelerate`, `Trainer` and Lightning wrap all of this.

## Exam traps
- No `set_epoch` → same shuffle every epoch.
- Saving from all ranks → N processes write the same file.
- `LOCAL_RANK` picks the GPU; `RANK` is global.
- DDP doesn't save memory; FSDP does.

## Recap
- DDP: replicate + all-reduce. FSDP: shard everything.
- torchrun → RANK / LOCAL_RANK / WORLD_SIZE; DistributedSampler + set_epoch.
- Rank 0 saves; `no_sync()` for accumulation.
