# Syllabus: chapter → lessons → drill

Every chapter of PyTorch Starter (01–17) maps to lessons and a 10-question topic drill. Chapter 00 (environment setup) has no lesson: it's about installing, not about PyTorch.

| Chapter | Lessons | Drill topic | Questions | Concepts covered |
|---|---|---|---|---|
| 01 · Tensors | [Tensors: shape, dtype, device, broadcasting](lessons/01-tensors.md), [Views, copies and shape operations](lessons/02-views.md) | Tensors & shapes | 16 | shape/dtype/device, default dtypes, devices, broadcasting, views vs copies, view/reshape/contiguous, cat/stack, gather, einsum, in-place ops, NumPy interop |
| 02 · Autograd | [Autograd: how gradients get computed](lessons/03-autograd.md) | Autograd | 14 | dynamic graph, scalar backward, accumulation, zero_grad, no_grad vs inference_mode, detach, retain_graph, leaves and retain_grad, in-place errors, autograd.grad, custom Function |
| 03 · nn.Module | [nn.Module: parameters, buffers, train and eval](lessons/04-modules.md) | nn.Module | 12 | defining models, registration (ModuleList/ModuleDict), buffers and persistence, train/eval, .to(), state_dict, apply, freezing, nn vs functional |
| 04 · Data | [Dataset and DataLoader](lessons/05-data.md) | Data loading | 13 | map vs iterable datasets, worker sharding, collate_fn, DataLoader defaults, pin_memory/non_blocking, workers as processes, seeding, samplers, random_split, loader bottleneck |
| 05 · Training loop | [The training loop, losses and optimizers](lessons/06-loop.md), [Checkpoints, resuming and training hygiene](lessons/07-checkpoints.md) | Training loop | 16 | loop anatomy, output layer/loss/target choice, ignore_index, AdamW and schedules, clipping, step order, checkpoints and resume, weights_only, map_location, seeding, overfit one batch, ln(C), early stopping |
| 06 · Vision | [Vision: CNNs and transfer learning](lessons/08-vision.md) | Vision & transfer learning | 11 | (B,C,H,W), normalization, augmentation on train only, CNN block, transfer learning, weights.transforms(), frozen BatchNorm, timm, channels_last |
| 07 · Transformers (incl. 07b) | [Transformers: attention and a mini GPT](lessons/13-attention.md), [Modern LLM blocks and the KV cache](lessons/14-modern-llm.md) | Transformers from scratch | 17 | self-attention, causal mask, multi-head, √d, pre-norm, SDPA, next-token objective, sampling, RMSNorm, RoPE, SwiGLU, GQA, KV cache size, prefill/decode |
| 08 · Performance | [Speed: precision, torch.compile and hidden syncs](lessons/09-precision-compile.md), [Memory: accumulation, checkpointing and the OOM ladder](lessons/10-memory.md) | Performance & memory | 19 | timing with synchronize, TF32, bf16/fp16 + GradScaler, autocast, torch.compile (recompiles, graph breaks, modes), hidden syncs, FlexAttention, fp8, profiler, accumulation (incl. token-level), activation checkpointing, memory tools, OOM ladder |
| 09 · Distributed | [Distributed training: DDP, FSDP and torchrun](lessons/18-distributed.md) | Distributed training | 15 | DDP vs FSDP2, ZeRO mapping, TP/PP, torchrun env vars, multi-node, DistributedSampler + set_epoch, rank-0 saving, module. prefix, no_sync, find_unused_parameters, NCCL hangs, effective batch |
| 10 · Hugging Face | [Hugging Face: transformers and datasets](lessons/15-huggingface.md) | Hugging Face | 13 | Auto classes, dtype/device_map, tokenizers and padding side, labels and -100, chat templates, generate options, datasets (Arrow, map, streaming), Trainer vs TRL vs plain PyTorch, cache/offline/gated models |
| 11 · LLM fine-tuning | [Fine-tuning LLMs: full, LoRA or QLoRA](lessons/16-lora.md), [SFT: the recipe and its gotchas](lessons/17-sft.md) | LLM fine-tuning | 18 | full FT memory, LoRA (α/r, B=0, targets), QLoRA (NF4, compute dtype), SFT recipe, prompt masking, pad=EOS trap, TRL options, PEFT + checkpointing, evaluation, merging, DPO/GRPO; hands-on follow-up: llm-tuning-playground |
| 12 · Deployment | [Saving and exporting models](lessons/19-saving-export.md), [Quantization and serving models](lessons/20-quantize-serve.md) | Saving, export & quantization | 15 | format choice, safe loading, safetensors, torch.export (dynamic_shapes, torch.cond), compile vs export, AOTInductor, ONNX, quantization sizes, torchao, LLM formats, FastAPI serving |
| 13 · Debugging | [Debugging: from error message to fix](lessons/11-errors.md), [Silent bugs and debugging habits](lessons/12-silent-bugs.md) | Debugging | 14 | error → fix table, device-side asserts, NaNs, silent bugs (broadcasting, softmax placement, view-as-transpose, BatchNorm, leakage), debugging habits |
| 14 · LLM serving | [LLM inference: prefill, decode and the memory wall](lessons/21-llm-inference.md), [Serving engines and vLLM](lessons/22-vllm.md) | LLM serving | 18 | prefill vs decode, TTFT/TPOT, bandwidth ceiling, batching, memory budget, streaming, continuous batching, PagedAttention, prefix caching, chunked prefill, speculative decoding, vLLM usage, benchmarking, setup choice, production checklist |
| 15 · Tabular & time series | [Tabular data: embeddings, preprocessing and the tree baseline](lessons/23-tabular.md), [Time series and sequence models](lessons/24-timeseries.md) | Tabular & time series | 21 | train-only preprocessing, unknown ids, categorical embeddings, gradient-boosting baseline, windows, time-based splits, seasonal naive, per-window normalization, Conv1d layout, LSTM shapes (h_n), packing, gradient clipping |
| 16 · Evaluation & metrics | [Splits and metrics](lessons/25-splits-metrics.md), [Imbalance, thresholds and calibration](lessons/26-thresholds-calibration.md) | Evaluation & metrics | 18 | train/val/test roles, k-fold/stratified/group/time CV, accuracy vs precision/recall/F1, ROC-AUC vs PR-AUC, balanced accuracy, regression metrics, accumulating metrics, thresholds, class weights, calibration, ECE, temperature scaling |
| 17 · Making training work | [Diagnosis, initialization and normalization layers](lessons/27-init-norm.md), [Regularization, the learning rate and hyperparameter search](lessons/28-regularization-tuning.md) | Making training work | 19 | under- vs overfitting, default/Kaiming/Xavier init, bias init for rare classes, BatchNorm/LayerNorm/GroupNorm, AdamW vs Adam weight decay, dropout, label smoothing, augmentation, LR range test, batch-size scaling, random search on log scales, Optuna |

Total: 269 questions, 23 of them choose-two, 10 with code to read.

## Mixed exam

30 questions in 40 minutes, drawn by domain weight:

| Domain | Weight | Topics |
|---|---|---|
| Foundations | 25% | Tensors & shapes, Autograd, nn.Module, Data loading |
| Training | 25% | Training loop, Vision & transfer learning, Performance & memory, Debugging |
| Tables, evaluation & tuning | 20% | Tabular & time series, Evaluation & metrics, Making training work |
| Transformers & LLMs | 15% | Transformers from scratch, Hugging Face, LLM fine-tuning |
| Scale & deploy | 15% | Distributed training, Saving, export & quantization, LLM serving |
