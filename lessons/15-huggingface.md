# Hugging Face: transformers and datasets

**Why it matters:** HF models are ordinary `nn.Module`s, so everything you know applies. HF adds standard loading, tokenizers, chat templates and a `Trainer`.

## Auto classes
Load the right architecture from a hub id:
```python
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
```
- `AutoModelForCausalLM` for LLMs; `AutoModelForSequenceClassification` and other heads for tasks.
- `dtype=torch.bfloat16` halves memory compared with fp32.
- `device_map="auto"` spreads a big model over the available GPUs (and CPU if needed).

## Tokenizers
Text ↔ `input_ids`, plus an `attention_mask` (1 = real token, 0 = padding).
- **Padding side:** **left** for batched generation with decoder-only models, because LLMs aren't trained to continue from padding tokens. Right padding is fine for training.
- No pad token? Many LLM tokenizers have none: set one (often `tok.pad_token = tok.eos_token`, with care, see Fine-tuning).

## Loss from labels
Pass `labels=input_ids` and the model computes the **shifted** next-token loss itself. Positions labelled `-100` are ignored, which is how prompts and padding are masked.

## Chat models
- Always format input with `tok.apply_chat_template(messages, add_generation_prompt=True)`. Every model family uses different special tokens, and a hand-written format silently degrades answers.
- `add_generation_prompt=True` appends the tokens that start an assistant turn. Without it the model may continue the user's message instead of replying.
- `generate()` options: `max_new_tokens`, `do_sample`, `temperature`, `top_p`, `repetition_penalty`. Use `do_sample=False` (greedy) for reproducible evaluation.

## datasets
- `load_dataset(hub_id)` or `load_dataset("json", data_files=...)`, then `.map(fn, batched=True)`, `.filter`, `.train_test_split`.
- Arrow-backed and memory-mapped: cheap on RAM even for large datasets.
- Too big to download? `load_dataset(..., streaming=True)` returns an `IterableDataset`; shuffle it with a buffer (`.shuffle(buffer_size=...)`). No random access.

## Trainer, TRL or plain PyTorch?
`Trainer` + `TrainingArguments` is the training loop with AMP, accumulation, DDP/FSDP, logging and checkpoints built in.
- Standard fine-tunes (classification, …): `Trainer`.
- LLM SFT / DPO: **TRL** (Fine-tuning lessons).
- Custom research loops: plain PyTorch.

## Where things live
- Cache: `~/.cache/huggingface` (move it with `HF_HOME`).
- Gated models (Llama, …): `hf auth login`.
- Offline: `HF_HUB_OFFLINE=1`.

## Exam traps
- Right padding in batched generation produces garbage after the pad tokens.
- Passing `labels` already shifted makes the model shift twice.
- Forgetting `add_generation_prompt=True` at inference.
- A streaming dataset has no `len()` or indexing.

## Recap
- Auto classes + `dtype=bfloat16` + `device_map="auto"`.
- Left padding to generate; `-100` to ignore labels.
- Chat templates everywhere, with `add_generation_prompt=True` at inference.
