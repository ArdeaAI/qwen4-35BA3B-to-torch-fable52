## One project, five coding agents

I asked five coding agents to build an educational PyTorch version of Qwen4-35B-A3B from the same brief. I wanted to review each build in phases, train a smaller model and talk to it. Mostly, I wanted to see whose code I’d enjoy maintaining.

Each implementation went through 3,600 pretraining updates, 800 fine-tuning updates and the same question. The [run records and graphs](eval/bench/) explain where the setups differed. The [comparison](eval/comparison.md) covers the code, the workflow and the replies.

Then I gave each agent [one open research prompt](eval/novel_prompt.md). What would it bet on if it could pick the problem? The [research review](eval/novel_research_eval.md) looks at the ideas and how to test them. Experimental results are still pending.

| Original implementation on `main` | Experiment on `novel_research_eval` |
|---|---|
| [Astra 6.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62) | [Transfer a correction between memories](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/tree/novel_research_eval) |
| [Astra 6.3](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63) | [Teach a decoder when to forget](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/tree/novel_research_eval) |
| [Carbon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon) | [Reduce interference between writes](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/tree/novel_research_eval) |
| [Fable 5.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52) | [Feed prediction errors to later layers](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/tree/novel_research_eval) |
| [Neon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon) | [Update a separate memory from prediction errors](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/tree/novel_research_eval) |

---

# qwen4-35BA3B-to-torch

Qwen4-35B-A3B's architecture in plain PyTorch, small enough to read and to train on a laptop.

This is an educational port of the model's topology, not its weights. The full-size model is built only to check that every tensor matches the official checkpoint. A tiny copy of the same architecture is then pre-trained, prompted, and post-trained, so each stage of a language model's life can be watched end to end.

> Written by Claude Fable 5.2 in the Claude Code CLI, one reviewed phase per commit. It is one of several builds of the same brief by different models and agents, kept to compare their choices and code style.

## Contents

- [qwen4-35BA3B-to-torch](#qwen4-35ba3b-to-torch)
  - [Contents](#contents)
  - [What is ported](#what-is-ported)
  - [Quick start](#quick-start)
  - [Usage](#usage)
    - [Train](#train)
    - [Prompt](#prompt)
    - [TUI](#tui)
  - [How it is checked](#how-it-is-checked)
  - [Project layout](#project-layout)
  - [Development](#development)
  - [Limitations](#limitations)
  - [Original README.md and prompts used for each model/harness](#original-readmemd-and-prompts-used-for-each-modelharness)
    - [Original Prompt](#original-prompt)
    - [Follow-up after phases](#follow-up-after-phases)
  - [License](#license)

## What is ported

```
tokens > embedding (248,320 x 2048) > copied into 4 residual streams
images > vision transformer (27 blocks) > patch merger > spliced in at image tokens
  40 decoder layers, in the pattern [DeltaNet, DeltaNet, DeltaNet, sparse attention] x 10
    each layer: gated residual > sequence mixer > gated residual > mixture of experts
    layer 2 only: a hashed bigram and trigram embedding is added first
  mixer collapses the 4 streams > output head
  multi-token prediction head: 1 more sparse-attention layer, drafting the tokens after the next
```

| Part | File in `qwentorch/model/` |
|---|---|
| 4 residual streams (hyper-connections) | `gated_residual.py` |
| Gated DeltaNet, the linear attention of 3 layers in 4 | `gated_delta_net.py` |
| Sparse attention: an indexer picks what each query attends to | `sparse_attention.py` |
| Mixture of experts: 256 experts, 8 routed per token, 1 shared | `mixture_of_experts.py` |
| Hashed n-gram embedding | `ngram_embedding.py` |
| Rotary positions over time, height and width | `rotary_embedding.py` |
| Vision tower and image splice | `vision_encoder.py`, `multimodal_model.py` |
| Multi-token prediction head | `multi_token_prediction.py` |
| State for token-by-token generation | `decoding_cache.py` |

Two configs share this topology:

| | `configs/qwen4-35b-a3b.json` | `configs/tiny.json` |
|---|---|---|
| Role | official, verbatim: shape checks only | everything that trains |
| Hidden size | 2048 | 256 |
| Decoder layers | 40 | 8 |
| Experts | 256 | 32 |
| Vision blocks | 27 | 4 |
| Vocabulary | 248,320 | 248,320 |

The tiny model has 162.5M parameters, most of them in the embedding and output head of the real vocabulary.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14. The device is MPS when there is one, else CUDA, else the CPU. Only MPS and the CPU have been run.

```
git clone https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-claude.git
cd qwen4-35BA3B-to-torch-claude
uv sync

uv run train                        # pre-train the tiny model
uv run prompt "Once upon a time"    # it continues the text
uv run train --stage posttrain      # teach it to hold a conversation
uv run prompt "Continue this story: One day, a little dog named Max found a red ball."
```

The first run fetches the official tokenizer and 50 MB of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) into `datasets/`, and draws 5,000 captioned images of shapes there.

## Usage

### Train

```
uv run train                                  # pre-train on stories and captioned shapes, from random weights
uv run train --stage posttrain                # post-train the latest pre-trained run on conversations
uv run train --slug my-run --step-count 500   # every setting is a flag
uv run train --help
```

| Flag | Default | Sets |
|---|---|---|
| `--stage` | `pretrain` | `pretrain` or `posttrain` |
| `--starting-run` | latest pre-trained run | the run post-training starts from |
| `--slug` | the stage | the run's name |
| `--step-count` | 1500, post-training 1000 | optimizer steps |
| `--model-config-path` | `configs/tiny.json` | the model to build |
| `--dense-attention-step-count` | 500, post-training 0 | steps before sparse attention's budget applies |
| `--draft-step-count` | 2 | tokens after the next one that the multi-token prediction head drafts; 0 turns it off |

A run is named `YYYYMMDD_HHMMSS-slug` and writes two directories. `ctrl-c` stops it cleanly: it still leaves its latest snapshot and its figure.

| Directory | Holds |
|---|---|
| `models/<run>/` | `config.json`, weight snapshots `step-*.pt` |
| `results/<run>/` | `steps.jsonl` (one line per step), `training_config.json`, `training.png` |

The objective adds four losses: the next token, the drafted tokens, the experts' load balance, and the indexers' imitation of attention. Each drafted token is another pass over the vocabulary, so drafting costs speed on text:

| `--draft-step-count` | Speed on text |
|---|---|
| 0 | 1 |
| 1 | about 0.7 |
| 2 | about 0.5 |

### Prompt

```
uv run prompt "Once upon a time"                          # the latest run's latest snapshot
uv run prompt "What color is the shape?" --image datasets/shapes/5000-images-64px/images/000002.png --temperature 0
uv run prompt "a" --run <run> --max-new-tokens 50         # a named run
```

A run is prompted the way it was trained:

| Run | Trained on | `uv run prompt` |
|---|---|---|
| pre-trained | raw documents: stories, captioned shapes | continues the text |
| post-trained | conversations: `Continue this story: ...`, five questions about a shape | replies and ends its turn |

A post-trained tiny model only answers what it was trained on. The image questions are `What is in the image?`, `How big is the shape?`, `What color is the shape?`, `What shape is it?` and `What color is the background?`

Sampling flags: `--temperature` (1.0, 0 takes the likeliest token), `--top-k` (20), `--top-p` (0.95), `--max-new-tokens` (200). `--image` can be repeated.

### TUI

```
uv run app
```

Train, prompt and browse past runs with their loss curves, by keys alone:

| Key | Does |
|---|---|
| `↑` `↓` | move |
| `enter` | open, start |
| `space` | change the highlighted setting: step to its next choice, or type it until `enter` |
| `backspace` | back, which stops a run or a reply in progress |
| `q` | quit |

`ctrl-c` interrupts it as it does any program, and the mouse stays the terminal's.

## How it is checked

No weights are downloaded. The official checkpoint contributes its config and the name and shape of every tensor, read from the file headers.

| Claim | Check |
|---|---|
| Same parameters as the official model | the full-size state dict equals the checkpoint's tensor names and shapes, all of them |
| Same forward pass | each module, and the whole model on text and images, equals `transformers`' `Qwen4MoeForConditionalGeneration` on shared random weights |
| Generation cache is exact | logits fed token by token equal logits over the whole sequence |
| Multi-token prediction head | `transformers` drops these weights, so the head follows [SGLang](https://github.com/sgl-project/sglang)'s serving code and is tested against a transcription of it |

`transformers` is a test dependency only. Nothing under `qwentorch/` imports it.

## Project layout

```
qwentorch/
├── app/        # entry points and TUI: parse input, render output
├── api/        # use-cases the app calls: typed in, typed events out
├── model/      # the Qwen4 topology: pure nn.Module, names mirror the checkpoint
├── training/   # loop, losses, optimizer
├── inference/  # generation loop, sampling
├── data/       # tokenizer, datasets, run snapshots and results
└── types/      # config and run types
configs/        # qwen4-35b-a3b.json (official), tiny.json (laptop scale)
scripts/        # fetch_reference.py: official config and tensor shapes, no weights
tests/          # one file per module, plus the oracle harness
datasets/  models/  results/   # created on use, ignored by git
```

Imports only point down: `app > api > {training, inference, data} > model > types`.

## Development

```
uv run poe devops    # lint, types, tests: the gate for every change
uv run poe lint      # ruff check
uv run poe format    # ruff format
uv run poe types     # ty
uv run poe test      # pytest
uv run scripts/fetch_reference.py   # refresh the official config and the tensor-shape fixture
```

The tests download the tokenizer on first use, and two of the TUI tests drive the app in a real pseudo-terminal.

## Limitations

- **Weights:** official weights are never loaded. The names and shapes match, but loading them is untested and the full model does not fit in laptop memory.
- **Sparse attention:** selection is a mask over dense attention. It computes the same result without the speed a gathering kernel would give.
- **Multi-token prediction:** the head is trained but generation does not use it. Its training objective is this repo's choice, since no public source states Qwen's.
- **Optimizer:** plain AdamW.
- **Input:** text and still images, no video.
- **Snapshots:** a snapshot loads only into the code that saved it. One saved before the model changed is refused with a message.


## Original README.md and prompts used for each model/harness

```
### qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.
```

### Original Prompt

```
Take a look at the ./README.md and come up with a starting plan. You should do this in logical phases where I review the code and make a commit or tell you to correct at the end of each phase before telling you to continue. You should start simply with the repo structure and where you plan to put everthing.
```

### Follow-up after phases

```
Overwrite the README.md with a proper one that follows typical OSS GitHub repo standards with a good, but concise usage guide inline. I did this same repo across several models/agents to compare the choices and code style of each. This one was Fable 5.2 in the claude-code cli.
```
then
```
Make the total number of optimizer updates configurable for every training stage this repository already implements. I need to enter an arbitrary positive integer in the TUI and specify it through the CLI for pretraining, supervised post-training, and DPO wherever those stages exist.

One step means one completed optimizer update. If I request 37 steps, a successful run must perform exactly 37 updates, including when a dataset traversal ends before step 37 or the limit falls partway through an epoch. Preserve the existing defaults and CLI flags when I omit the override. Follow this repo's naming and UI conventions. Show the selected total before starting, validate the value, and make progress and the final checkpoint reflect the completed count.

Inspect each stage first. If both interfaces already satisfy this, verify them and leave the implementation alone. Limit edits to the step controls and their focused tests. Preserve model presets, architecture, objectives, tokenization, and data loading.

Verify an off-menu count, invalid input, and default behavior. Report the exact command, TUI keys, test results, and any failure for every supported stage. Leave changes uncommitted and unstaged.
```


## License

[MIT License with Attribution](LICENSE) - Copyright (c) 2026 Ardea AI Corp.
