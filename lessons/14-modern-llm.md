# Modern LLM blocks and the KV cache

**Why it matters:** Llama, Qwen and Mistral keep the GPT skeleton but swap four parts. The KV cache that makes generation fast is also what limits how many users a server can handle.

## Four swaps
| Part | GPT-2 style | Llama style | Why |
|---|---|---|---|
| Norm | `LayerNorm` | **RMSNorm** | cheaper: rescales by the root mean square, no mean subtraction or bias |
| Positions | learned position embedding | **RoPE**: rotate q and k by position | relative positions, longer contexts |
| MLP | `Linear → GELU → Linear` | **SwiGLU**: `down(silu(gate(x)) * up(x))` | better quality per parameter |
| Attention | one k/v head per q head | **GQA**: groups of q heads share a k/v head | KV cache 4–8× smaller |

- **RoPE** is applied to **q and k only**, not v, inside every attention layer. Nothing is added to the token embeddings.
- **GQA** sits between multi-head (one k/v head per q head) and multi-query (one k/v head total). With 32 q heads and 8 kv heads, the cache is 4× smaller.

## The KV cache
Keys and values of past tokens never change, so generation stores them instead of recomputing the whole prefix each step.
- **Prefill:** the whole prompt runs in one parallel pass and fills the cache.
- **Decode:** one token per step; it computes q, k, v for the new token only and attends over the cache.

<div class="dia"><svg viewBox="0 0 640 150" role="img" aria-label="Prefill processes all prompt tokens at once and writes their keys and values to the cache. Each decode step processes one new token and appends one key/value entry."><text x="20" y="30">prefill</text><rect class="y" x="100" y="12" width="260" height="30"/><text x="150" y="33" class="ty">prompt tokens, one pass</text><text x="20" y="80">cache</text><rect class="b" x="100" y="62" width="260" height="30"/><rect class="g" x="365" y="62" width="40" height="30"/><rect class="g" x="410" y="62" width="40" height="30"/><rect class="o" x="455" y="62" width="40" height="30"/><text x="20" y="130">decode</text><text x="365" y="130" class="m">one token per step, appends one k/v entry</text><line class="ln" x1="385" y1="112" x2="385" y2="92"/></svg></div>

## How big is it?
`KV bytes = 2 · layers · kv_heads · head_dim · tokens · bytes_per_value`
- The 2 is for keys **and** values.
- Llama-3-8B (32 layers, 8 kv heads, head_dim 128, bf16): `2·32·8·128·2` = 128 KiB per token, so about **1 GiB per sequence at 8k context**.
- It grows linearly with batch × context. It's the KV cache, not the weights, that caps how many concurrent requests fit.

## Exam traps
- RoPE rotates q and k; it doesn't touch v or the embeddings.
- GQA shrinks the KV cache, not the number of query heads.
- Doubling the context doubles the KV cache per sequence.
- Without a cache, each new token re-runs attention over the whole prefix.

## Recap
- RMSNorm, RoPE, SwiGLU, GQA: same skeleton, better parts.
- Prefill fills the cache in parallel; decode adds one token at a time.
- KV size = 2 · layers · kv_heads · head_dim · tokens · bytes.
