# LLM inference: prefill, decode and the memory wall

**Why it matters:** serving an LLM isn't serving a classifier. Each request is hundreds of forward passes, and the bottleneck is memory bandwidth, not compute.

<div class="dia"><svg viewBox="0 0 640 160" role="img" aria-label="Timeline of one request: prefill is one parallel pass over the prompt, ending at the first token (TTFT). Then decode produces one token per step; the gap between tokens is TPOT."><rect class="y" x="20" y="40" width="200" height="44"/><text x="60" y="67" class="ty">prefill (prompt)</text><rect class="b" x="230" y="40" width="50" height="44"/><rect class="b" x="290" y="40" width="50" height="44"/><rect class="b" x="350" y="40" width="50" height="44"/><rect class="b" x="410" y="40" width="50" height="44"/><text x="475" y="67" class="m">… decode</text><line class="ln" x1="20" y1="105" x2="230" y2="105"/><text x="80" y="125">TTFT</text><line class="ln" x1="290" y1="105" x2="340" y2="105"/><text x="290" y="125">TPOT</text><text x="20" y="25" class="m">compute-bound</text><text x="230" y="25" class="m">memory-bandwidth bound</text></svg></div>

## Two phases
| | Prefill | Decode |
|---|---|---|
| What | whole prompt in one parallel pass; fills the KV cache | one new token per pass, reading the cache |
| Bound by | **compute** (big matmuls, like training) | **memory bandwidth**: each step reads all weights + KV cache |
| User sees | **TTFT**: time to first token | **TPOT / ITL**: time per output token |

Long prompts hurt TTFT; long answers multiply TPOT.

## The decode ceiling
At batch 1, every token needs one full read of the weights:
`max tokens/s per stream ≈ memory bandwidth / weight bytes`
- An 8B model in bf16 is 16 GB. On a 1 TB/s GPU: at most ~60 tok/s per stream.
- Int8/int4 weights raise that ceiling: fewer bytes to read per token.
- A faster-compute GPU with the same bandwidth barely helps decode.

## Batching is cheap during decode
One weight read serves every sequence in the step. So total throughput grows much faster than per-user latency as the batch grows, until compute or KV-cache memory runs out. Throughput and latency trade off: more concurrency = more tokens/s overall, slightly slower per user.

## Memory budget
`VRAM ≈ weights + KV cache + a little for activations`
- The KV cache grows with **batch × context length** (KV formula in the modern-LLM lesson).
- It decides how many users fit at once. Long contexts eat concurrency.

## Streaming
Stream tokens to the user as they're produced (Server-Sent Events). Perceived latency is then TTFT, not the full generation time. HF `TextIteratorStreamer` + FastAPI does this for a demo, but has no batching across requests.

## Exam traps
- Decode speed depends on memory bandwidth, not FLOPs.
- Batching raises total throughput much more than it raises per-user latency.
- TTFT depends on the prompt length; TPOT on model size and batch.
- Quantizing weights helps decode speed even when compute isn't the limit.

## Recap
- Prefill: compute-bound, TTFT. Decode: bandwidth-bound, TPOT.
- tok/s per stream ≤ bandwidth / weight bytes.
- KV cache size caps concurrency; batching buys throughput.
