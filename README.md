# PyTorch sprint trainer

A free, single-page study tool for learning PyTorch, from tensors to tabular data, evaluation, LLM fine-tuning and serving, in short sessions. It follows the chapters of the PyTorch Starter pocket course.

**Try it:** https://pilillo.github.io/pytorch-sprint-trainer/

## How it works

- **Learn first.** 28 illustrated micro-lessons (3–5 minutes each), grouped into five domains: Foundations, Training, Tables/evaluation/tuning, Transformers & LLMs, and Scale & deploy. Each has the key ideas, a table of what to remember, common traps and a recap, and ends with a quiz on the same topic. The lessons are plain Markdown in [`lessons/`](lessons/), so you can also read them here on GitHub.
- **10-question sprints** with instant feedback: every answer comes with a short explanation of why it's right and why the tempting wrong one is wrong.
- **Spaced repetition.** Questions you get right come back after a few days, then less and less often. Misses come back the same day.
- **Topic drills and mastery.** 17 topics, one per chapter. Click a topic to drill only that topic.
- **Cheat sheets.** One short card per topic.
- **Mixed exam.** 30 questions in 40 minutes, weighted by domain (25 / 25 / 20 / 15 / 15), with no feedback until the end, then a score per domain and topic. Aim for 80%. It's a self-check, not a certification.
- **Exam-style questions.** Mostly situations, error messages and code to read, plus "choose two" questions. The right answer isn't given away by being the longest option.
- Progress is saved in your browser only (localStorage). No accounts and no tracking.

The bank has 269 original questions. [SYLLABUS.md](SYLLABUS.md) maps every chapter to its lessons, drill and concepts.

## Going further

- **LLM fine-tuning hands-on:** [llm-tuning-playground](https://github.com/pilillo/llm-tuning-playground) runs SFT, DPO and GRPO with LoRA/QLoRA from YAML configs, on CUDA, Apple Silicon or CPU. It's the natural next step after the fine-tuning lessons.

## Run it locally

Lessons load with `fetch`, so serve the folder instead of opening the file directly:

```sh
python3 -m http.server
# then open http://localhost:8000
```

## Facts are checked against the official docs

Every checkable fact (defaults, API behaviour, flags) is listed in [`facts.json`](facts.json) with a quote from the official PyTorch, Hugging Face (transformers, datasets, PEFT, TRL, bitsandbytes, safetensors) or vLLM documentation, or the scikit-learn docs, and the exact course wording that states it. The downloaded pages are kept in [`sources/`](sources/) as evidence. PyTorch pages are pinned to version 2.15.

```sh
python3 tools/check_facts.py .            # check against the saved sources
python3 tools/check_facts.py . --fetch    # download the sources again first
```

A GitHub Action runs this, rebuilds the page, and drives the app in a headless DOM on every push. Every Monday it downloads the docs again and fails if a source changed what it says.

## Contributing

Found a wrong answer, an outdated fact or a confusing explanation? Open an issue or a pull request.

- Questions, topics, cheat sheets and exam settings are in [`course.json`](course.json). Each question is `[topic, question, [correct, wrong, wrong, wrong], explanation]`; options are shuffled on screen. For "choose two", list both correct options first, use 5 options and add `2` as a fifth field. Put code between triple backticks in the question text.
- Lessons are Markdown files in `lessons/`, listed in reading order in `lessons/index.json`.
- Keep the correct option about as long as the wrong ones. Don't reword a question's text unless it's wrong: progress is keyed by it.
- If you state a default or an API behaviour, add it to `facts.json`.

Then rebuild and check:

```sh
python3 tools/build.py . --template tools/template.html
python3 tools/check_facts.py .
npm install --prefix /tmp/t jsdom marked@12.0.2 && NODE_PATH=/tmp/t/node_modules node tools/smoke_test.js .
```

## Disclaimer

Not affiliated with, endorsed by, or sponsored by PyTorch, the Linux Foundation, Hugging Face or the vLLM project. PyTorch is a trademark of the Linux Foundation. All questions are original practice material.

## License

[MIT](LICENSE)
