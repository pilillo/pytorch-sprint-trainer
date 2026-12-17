# Serving engines and vLLM

**Why it matters:** a serving engine turns the same GPU into many more users per second. Knowing its features tells you which knob fixes which problem.

## What an engine adds
- **Continuous batching:** requests join and leave the running batch at **every decode step**, instead of the whole batch waiting for its slowest request.
- **PagedAttention:** the KV cache is stored in fixed-size **blocks**, like OS memory pages. Little fragmentation, so many more sequences fit in the same VRAM.
- **Prefix caching:** a shared system prompt or chat history is prefilled once and reused.
- **Chunked prefill:** long prompts are split so they don't stall everyone else's decode steps.
- **Speculative decoding:** a small draft model (or extra heads) proposes several tokens; the big model verifies them in one pass. 2–3× faster decode when the draft guesses well.
- Quantized weights and KV cache (AWQ, GPTQ, fp8), **tensor parallelism** (`--tensor-parallel-size`), multi-LoRA, and an **OpenAI-compatible API**.

## vLLM in practice
```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096 \
    --enable-lora --lora-modules json-extractor=outputs/11/lora_adapter
```
- Clients use the OpenAI API at `http://localhost:8000/v1`. The request's `"model"` picks the base model or an adapter by name (`json-extractor`), **per request**, on one engine.
- A merged model is served like any model: `vllm serve outputs/11b/merged`.
- `--gpu-memory-utilization` is the fraction of GPU memory the vLLM instance may use. What the weights leave becomes KV cache.
- Lower `--max-model-len` to reserve less cache per sequence and fit more of them.
- `--tensor-parallel-size N` splits the model across N GPUs.

## Benchmark before tuning
`vllm bench serve --model … --dataset-name random --random-input-len 512 --random-output-len 128 --max-concurrency 16` reports TTFT, TPOT and ITL percentiles and throughput. Rerun at several concurrency levels: latency and throughput trade off.

## Choosing a setup
| Situation | Use |
|---|---|
| laptop / CPU, one user | llama.cpp or Ollama with a GGUF model |
| one GPU, demo, few users | HF `generate` + streaming, or vLLM |
| many users, production | vLLM or SGLang; TensorRT-LLM for peak NVIDIA performance |
| GPU older than Volta (GTX 10xx) | HF `generate` in fp32, or llama.cpp |

## Production checklist
- Cap `max_tokens`; set request timeouts.
- Limit concurrency: a queue, not an OOM, should absorb bursts.
- Pin the model revision, and its chat template.
- Scrape metrics: vLLM serves Prometheus metrics at `/metrics` (e.g. `vllm:time_to_first_token_seconds`).
- Track p50/p99 TTFT and TPOT, not averages.
- Load-test with realistic prompt and answer lengths.

## Exam traps
- Static batching waits for the longest request; continuous batching doesn't.
- PagedAttention is about KV-cache memory, not about attention math.
- Speculative decoding speeds up decode only when the draft is often right.
- Averages hide tail latency: watch p99.

## Recap
- Continuous batching + paged KV cache = many more users per GPU.
- vLLM: OpenAI API, per-request LoRA adapters, `/metrics`.
- Benchmark at several concurrencies; track p99 TTFT and TPOT.
