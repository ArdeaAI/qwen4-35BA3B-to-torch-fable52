# qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./models/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.

## Layout

```
qwentorch/
├── app/        # entry points and TUI: parse input, render output
├── api/        # use-cases the app calls: typed in, typed events out
├── model/      # the Qwen4 topology: pure nn.Module, names mirror the checkpoint
├── training/   # loop, losses, optimizer
├── inference/  # generation loop, sampling
├── data/       # tokenizer, datasets, run snapshots and results
└── types/      # config and run types
configs/        # qwen4-35b-a3b.json (official, verbatim), tiny.json (same topology, laptop scale)
scripts/        # fetch_reference.py: official config and tensor shapes, no weights
tests/          # transformers is the test oracle, never imported by qwentorch
```

Imports only point down: `app > api > {training, inference, data} > model > types`.

## Usage

```
uv run train                                  # pre-train configs/tiny.json on TinyStories and captioned shapes
uv run train --slug my-run --step-count 500   # every training setting is a flag, see --help
uv run train --stage posttrain                # post-train the latest pre-trained run on conversations
uv run train --draft-step-count 0             # next-token loss alone: the multi-token prediction head is left untrained
uv run prompt "Once upon a time"              # prompt the latest run's latest snapshot
uv run prompt "a" --image shape.png --run 20261209_015742-pretrain --temperature 0   # an image first, a named run, sampling flags
uv run app                                    # all of it from a TUI: train, prompt, browse runs
```

A run is prompted the way it was trained:

| Run | Trained on | `uv run prompt` |
|---|---|---|
| pre-trained | raw documents: stories, captioned shapes | continues the text |
| post-trained | conversations: `Continue this story: ...`, five questions about a shape | replies to the text and ends its turn |

A post-trained tiny model only answers what it was trained on:

```
uv run prompt "Continue this story: One day, a little dog named Max found a red ball."
uv run prompt "What color is the shape?" --image datasets/shapes/5000-images-64px/images/000002.png --temperature 0
```

The image questions: `What is in the image?`, `How big is the shape?`, `What color is the shape?`, `What shape is it?`, `What color is the background?`

A run is named `YYYYMMDD_HHMMSS-slug` and writes two directories:

| Directory | Holds |
|---|---|
| `models/<run>/` | `config.json`, weight snapshots `step-*.pt` |
| `results/<run>/` | `steps.jsonl` (one line per step), `training_config.json`, `training.png` |

Training holds the model to more than the next token. At every position the multi-token prediction head (`mtp.*` in the checkpoint) drafts the `--draft-step-count` tokens after it, and their loss joins the objective at `--draft-loss-weight`:

| `--draft-step-count` | Trains | Speed on text |
|---|---|---|
| 0 | body | 1 |
| 1 | body and head, one token past the next | about 0.7 |
| 2 (default) | body and head, two tokens past the next | about 0.5 |

Each drafted token is another pass over the vocabulary. Prompting does not use the head.

`uv run app` is driven by keys alone:

| Key | Does |
|---|---|
| `↑` `↓` | move |
| `enter` | open, start |
| `space` | change the highlighted setting: step to its next choice, or type it until `enter` |
| `backspace` | back, which stops a run or a reply in progress |
| `q` | quit |

`ctrl-c` interrupts it as it does any program, and the mouse stays the terminal's. A run stopped either way leaves its latest snapshot and its figure.
