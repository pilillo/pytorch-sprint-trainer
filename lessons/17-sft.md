# SFT: the recipe and its gotchas

**Why it matters:** most failed fine-tunes aren't about the optimizer. They come from the data format, the label mask or the padding token.

## The recipe
1. **Data:** `{prompt, completion}` pairs or chat `messages`. A few hundred to a few thousand **clean** examples beat many noisy ones.
2. **Format** with the model's **chat template**, the same one used at inference.
3. **Mask the prompt:** labels = `-100` on prompt tokens, so the loss covers only the answer.
4. **LoRA:** `r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear"`.
5. **Train:** LR `1e-4…2e-4` (much higher than full fine-tuning), 1–3 epochs, cosine + warmup, bf16, gradient checkpointing for bigger models.
6. **Evaluate on held-out data with generation,** not just loss (below).
7. **Ship:** save the adapter or merge it (previous lesson).

## Label masking
```
tokens:  <user> What is 2+2? <assistant> 4 <eos> <pad> <pad>
labels:   -100  -100 ... -100   -100     4 <eos> -100  -100
```
The **EOS stays in the labels**: that's how the model learns to stop.

## TRL SFTTrainer
- With a **prompt-completion** dataset, the loss is on the completion only by default (`completion_only_loss`).
- With a **conversational** dataset, `assistant_only_loss=True` trains only on assistant turns.
- `packing=True` packs several short examples into one sequence: no paying for padding.
- `max_length` caps sequence length.

## The pad = EOS trap
Many LLMs have no pad token, so people set `tok.pad_token = tok.eos_token`. If you then build labels with `labels[input_ids == pad_id] = -100`, **every EOS is masked too**. The model never learns to stop and rambles until `max_new_tokens`. Build labels from the **unpadded** sequence, or mask by attention mask/length.

## Other gotchas
- **Gradient accumulation:** the loss is per token, so normalize by the total number of answer tokens in the accumulated batch. Recent `Trainer`/TRL do this; hand-written loops often don't.
- **Gradient checkpointing with PEFT:** `model.enable_input_require_grads()`, `use_reentrant=False`, and `model.config.use_cache=False` while training.
- **Generation for eval:** left padding, `do_sample=False`, and `pad_token_id=`.
- **Loss → 0 fast and outputs get weird:** overfitting. Fewer epochs, a lower LR, or more data.
- **The model copies your data's quirks,** formatting mistakes included. Read samples before training.

## Evaluating
- **Task metric first:** exact match, F1, unit tests — whatever "correct" means for you.
- **Regressions:** run a few general benchmarks (`lm-eval-harness`) before and after, to check you didn't break general skills.
- **LLM-as-judge** for open-ended answers is useful but biased (length, position, self-preference). Validate it against some human labels.

## Beyond SFT
TRL also has `DPOTrainer` (preference pairs) and `GRPOTrainer` (RL with reward functions).

**Hands-on next step:** [llm-tuning-playground](https://github.com/pilillo/llm-tuning-playground) runs SFT, DPO and GRPO with LoRA/QLoRA from YAML configs, with before/after evaluation, side-by-side chat and merging. It runs on CUDA, Apple Silicon or CPU.

## Exam traps
- Masking every pad token when pad = EOS removes the stop signal.
- Training on prompt tokens too spends capacity on copying questions.
- A different prompt format at inference than in training.
- Low validation loss ≠ correct generated answers.

## Recap
- Chat template, prompt masked with `-100`, EOS kept.
- LoRA LR 1e-4…2e-4, 1–3 epochs, bf16, packing for short examples.
- Evaluate by generating, plus a regression check.
