# Transformers: attention and a mini GPT

**Why it matters:** this is the architecture behind every LLM. After seeing it in ~100 lines, Hugging Face model code stops being magic.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="A GPT: token ids plus positions go through embeddings, then N blocks, each with attention and an MLP in pre-norm residual form, then a final LayerNorm and a Linear head producing logits of shape B by T by vocab."><rect class="b" x="10" y="60" width="90" height="44"/><text x="20" y="87">ids (B,T)</text><rect class="b" x="115" y="60" width="100" height="44"/><text x="125" y="80">tok + pos</text><text x="125" y="97">embedding</text><rect class="y" x="235" y="20" width="200" height="124"/><text x="265" y="42" class="ty">Block × N</text><text x="250" y="75" class="ty">x += Attn(LN(x))</text><text x="250" y="105" class="ty">x += MLP(LN(x))</text><rect class="b" x="455" y="60" width="70" height="44"/><text x="463" y="87">LN+Lin</text><rect class="f" x="540" y="60" width="90" height="44"/><text x="548" y="80" class="m">logits</text><text x="548" y="97" class="m">(B,T,V)</text><line class="ln" x1="100" y1="82" x2="115" y2="82"/><line class="ln" x1="215" y1="82" x2="235" y2="82"/><line class="ln" x1="435" y1="82" x2="455" y2="82"/><line class="ln" x1="525" y1="82" x2="540" y2="82"/></svg></div>

## Self-attention
Each token produces a **query**, a **key** and a **value**. The output is `softmax(Q·Kᵀ / √d) · V`: every token takes a weighted mix of the values, weighted by how well its query matches each key.
- **Causal mask:** token *t* may only attend to tokens ≤ *t*. Without it, training "cheats" by reading the next token it must predict.
- **Multi-head:** *h* attentions run in parallel on `d/h`-dimensional slices, then concatenate. Same cost as one big head, more patterns.
- **√d scaling** keeps the dot products from growing with `d` and saturating the softmax.
- **Use `F.scaled_dot_product_attention(q, k, v, is_causal=True)`.** It picks FlashAttention or memory-efficient kernels automatically.

## The block
- **Pre-norm residual:** `x = x + f(LN(x))`. The residual path carries the signal straight through, which keeps deep stacks trainable.
- **Attention** mixes information **across** tokens; the **MLP** processes each token **separately**.

## Training objective
Next-token prediction. The targets are the inputs shifted by one:
```python
logits = model(idx[:, :-1])                       # (B, T, V)
loss = F.cross_entropy(logits.reshape(-1, V), idx[:, 1:].reshape(-1))
```
`cross_entropy` wants `(N, C)` logits and `(N,)` targets, hence the flattening.

## Generation
Feed the sequence, take the **last** position's logits, divide by the **temperature**, optionally keep the **top-k**, sample, append, repeat.
- Temperature < 1 sharpens the distribution (safer); > 1 flattens it (more random); greedy is the limit at 0.
- Top-k keeps only the k most likely tokens before sampling.
- Crop the context to the model's maximum length (learned positions have a fixed size).

## Exam traps
- Without the causal mask, training loss is suspiciously low and generation is garbage.
- Targets are the inputs shifted by one, not the inputs.
- Multi-head attention doesn't multiply the cost by *h*.
- Generation uses only the last position's logits.

## Recap
- Attention = `softmax(QKᵀ/√d)V`, causal for LMs; use SDPA.
- Pre-norm residual blocks: attention across tokens, MLP per token.
- Train on shifted targets; generate with temperature and top-k.
