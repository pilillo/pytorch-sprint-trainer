# Fine-tuning LLMs: full, LoRA or QLoRA

**Why it matters:** the method decides whether a 7B model fits on one consumer GPU or needs a server rack.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="LoRA: the frozen weight W is kept as is; a small trainable path A then B, of rank r, is added, scaled by alpha over r. The output is W x plus (alpha/r) times B A x."><rect class="b" x="20" y="60" width="80" height="44"/><text x="50" y="87">x</text><rect class="f" x="170" y="15" width="200" height="50"/><text x="190" y="45" class="m">W (frozen, d×d)</text><rect class="g" x="170" y="100" width="90" height="50"/><text x="180" y="130">A (r×d)</text><rect class="g" x="280" y="100" width="90" height="50"/><text x="290" y="130">B (d×r) = 0</text><rect class="y" x="440" y="60" width="180" height="44"/><text x="450" y="87" class="ty">Wx + (α/r)·BAx</text><line class="ln" x1="100" y1="75" x2="170" y2="40"/><line class="ln" x1="100" y1="90" x2="170" y2="125"/><line class="ln" x1="260" y1="125" x2="280" y2="125"/><line class="ln" x1="370" y1="40" x2="440" y2="75"/><line class="ln" x1="370" y1="125" x2="440" y2="90"/><text x="170" y="166" class="m">trainable: ~0.1–1% of params; B starts at 0, so training starts from the base model</text></svg></div>

## Three methods
- **Full fine-tuning** updates every weight. Best quality, but about **16 bytes/param** with mixed precision and AdamW: bf16 weights and grads (2 + 2), fp32 master weights (4), two AdamW moments (4 + 4). Rarely worth it on one GPU.
- **LoRA** freezes the model and learns a low-rank update `W + (α/r)·B·A` on chosen linear layers. Trainable params are ~0.1–1%, and the adapter is a few MB.
- **QLoRA** is LoRA on a **4-bit NF4-quantized** frozen base (bitsandbytes), with computation in bf16. It's how 7–8B models fit on a consumer GPU.

| Model | Full FT | LoRA (bf16) | QLoRA (4-bit) |
|---|---|---|---|
| 0.5B | ~8 GB | ~3 GB | ~2 GB |
| 7–8B | ~120 GB | ~20 GB | ~8–10 GB |

Rough figures for ~512-token sequences with gradient checkpointing; longer sequences need more activation memory.

## LoRA details
- **B is initialized to zeros**, so `BA = 0` at the start: the adapted model begins exactly as the base model.
- **Scaling** is `lora_alpha / r`. PEFT's defaults are `r=8`, `lora_alpha=8`. A common recipe: `r=16, lora_alpha=32, lora_dropout=0.05`.
- **Which layers:** PEFT's defaults target the attention query and value projections only. `target_modules="all-linear"` adapts every linear layer, as in QLoRA, and usually works better.
- Higher `r` means more capacity and more trainable params.

## QLoRA setup
```python
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
```
- **NF4** is the 4-bit data type from the QLoRA paper, built for normally distributed weights; use it for training 4-bit bases.
- The **compute dtype** is what the matmuls run in; the stored weights stay 4-bit.

## Shipping an adapter
- `model.save_pretrained(dir)` saves only the adapter.
- `merged = model.merge_and_unload()` folds it into the base for a plain model (vLLM, llama.cpp). It returns the merged model; it's not in-place.
- **After QLoRA, don't merge into the 4-bit base.** Reload the base in bf16, load the adapter (`PeftModel.from_pretrained`), then merge.

To try these settings end to end, see [llm-tuning-playground](https://github.com/pilillo/llm-tuning-playground) (next lesson).

## Exam traps
- LoRA saves memory on gradients and optimizer state, not on the frozen weights. QLoRA shrinks those too.
- A fresh LoRA model gives the same outputs as the base (B = 0).
- Doubling `r` with `lora_alpha` fixed halves the scaling.
- Merging into a 4-bit base loses precision.

## Recap
- Full FT ≈ 16 bytes/param; LoRA trains ~0.1–1%; QLoRA adds a 4-bit NF4 base.
- Update = `(α/r)·BA`, B starts at 0; `all-linear` targets.
- Save the adapter, or merge into a bf16 base.
