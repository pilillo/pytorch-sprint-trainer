# Speed: precision, torch.compile and hidden syncs

**Why it matters:** TF32, bf16 autocast and `torch.compile` are one-line changes that often give a 2–4× speed-up. Timing them wrongly makes you believe the opposite.

## Measure first
- **GPU calls are asynchronous.** A Python timer around GPU code measures only the kernel launches. Call `torch.cuda.synchronize()` before reading the clock, and warm up first (the first iterations include allocation and compilation).
- `torch.profiler` gives the full picture: which ops take time, CPU vs GPU, gaps.

## Precision
| Technique | How | Note |
|---|---|---|
| TF32 matmuls (Ampere+) | `torch.set_float32_matmul_precision("high")` | default is `"highest"` (full fp32) |
| bf16 autocast | `with torch.autocast("cuda", dtype=torch.bfloat16):` | no GradScaler needed |
| fp16 autocast (pre-Ampere) | autocast `float16` + `torch.amp.GradScaler("cuda")` | scaler prevents gradient underflow |

- **Autocast, not `.half()`.** Autocast runs matmuls and convs in low precision and keeps precision-sensitive ops (reductions, softmax, losses) in fp32. Wrap the forward and the loss, not `backward()`.
- **bf16 vs fp16:** bf16 has fp32's exponent range, so small gradients don't underflow and no scaling is needed. fp16 has a narrow range: use a `GradScaler`. Check support with `torch.cuda.is_bf16_supported()`.
- **Old GPUs** (before Volta, e.g. GTX 10xx): no fast fp16 or bf16. Stay in fp32 there.

## torch.compile
`model = torch.compile(model)` traces the model and generates fused kernels (typically 1.2–2× faster).
- **The first calls are slow:** that's compilation. Measure after warm-up.
- **New input shapes trigger recompiles.** Use fixed shapes (pad, `drop_last=True`) or `dynamic=True`.
- **Graph breaks** (unsupported Python, data-dependent control flow) split the graph and cost speed. Find them with `TORCH_LOGS=graph_breaks`.
- **Modes:** `"reduce-overhead"` uses CUDA graphs to cut Python and launch overhead (good for small batches); `"max-autotune"` also searches for the fastest kernels and compiles longer.

## Hidden syncs
These force the CPU to wait for the GPU, which stalls the pipeline:
`.item()`, `.cpu()`, `.tolist()`, `print(tensor)`, and a Python `if` on a CUDA tensor's value.
Keep them out of the hot loop, or do them every N steps.

## Other wins
- `AdamW(..., fused=True)`: one fused kernel for the update.
- `channels_last` memory format for CNNs.
- Faster data loading if the GPU is waiting (Data lesson).
- **FlexAttention** (`torch.nn.attention.flex_attention` + `create_block_mask`): custom attention masks (sliding window, document masking) that still run as fused kernels.
- **fp8 training** on Ada/Hopper/Blackwell GPUs (torchao `convert_to_float8_training`): pays off for big models.

## Profiling
`torch.profiler` records CPU and GPU activity per op. Look for the ops that dominate GPU time, gaps where the GPU waits (data loading, syncs), and many tiny kernels (launch overhead, a job for `torch.compile`).

## Exam traps
- Timing GPU code without `synchronize()` measures launch time, not compute.
- bf16 doesn't need a GradScaler; fp16 does.
- Variable sequence lengths make `torch.compile` recompile again and again.
- `loss.item()` every step is a sync per step.

## Recap
- Sync and warm up before timing; profile before optimizing.
- TF32 + bf16 autocast + `torch.compile` are the big three.
- Keep `.item()` and prints out of the hot loop.
