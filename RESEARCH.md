# Surprise feedback: write the error, not the observation

This is a research proposal with a runnable first experiment. Nothing in it has been run yet, so every result
below is a prediction. The [Observations](#observations) section is empty on purpose.

## The insight

A causal language model never sees its own predictions. At position t it reads token t, and nothing in its input
says whether that token was expected. Its fast-weight layers (here Gated DeltaNet, 3 of every 4 layers) therefore
have to decide what to store from the observation alone, although most of an observation is what the slow weights
would have said anyway.

Surprise feedback hands the upper layers that missing quantity:

1. A small readout predicts the next token from the residual streams entering layer L, through the model's own output embedding.
2. When the next token arrives, the readout's error about it is added to the streams at that token's position, before layer L.

The error is the gradient of the readout's log-likelihood with respect to its hidden state, so it costs a forward pass and no backward pass:

```
innovation = W_out[token] - sum over the vocabulary of p(v) * W_out[v]
signal     = unit_rms(innovation) * (1 - p(token))        # near zero for an expected token
surprisal  = -log p(token) / log(vocabulary size)         # one scalar
streams[t] += inject(signal) + surprisal * surprisal_direction
```

Because the readout sits below the layers it feeds, position t at layer L needs only position t - 1 below layer L.
Training stays one parallel pass over the sequence, with no recurrence over depth and no second pass.

**Hypothesis.** With the error in its input, a fixed-size delta-rule memory can store corrections to the slow
weights' predictions and spend no capacity on what they already predict. Recall of context that contradicts the
weights should improve, and the advantage should grow with the amount of predictable material in between.

A Gated DeltaNet's own delta rule already removes redundancy, but against the memory's contents. This removes it against the slow weights.

## Why it could matter

- **Memory per parameter.** Linear-attention and state-space memories are bounded by their state size. If most of what they are asked to store is predictable, most of that state is wasted. A cheap signal that says what is new would raise their effective capacity without making them larger.
- **In-context override.** The hard case for a deployed model is context that contradicts its training (a renamed API, a corrected fact, a user's convention). That is exactly the input where the error is large and the observation alone looks ordinary.
- **A test-time learning signal without test-time gradients.** Dynamic evaluation shows that output-loss gradients carry useful adaptation signal. Feeding them forward lets the model's existing learned memory decide what to do with them, inside one forward pass.
- **It composes.** The module is an addition to the residual streams. It needs no change to the layers and starts as an exact no-op.

## Closest prior work

| Work | What it does | How this differs |
|---|---|---|
| Rocki, [Surprisal-Driven Feedback in Recurrent Networks](https://arxiv.org/abs/1608.06027) (2016), and [Surprisal-Driven Zoneout](https://arxiv.org/abs/1610.07675) | Feeds the previous step's prediction error back into an LSTM as an extra input. The closest precedent for the idea itself. | Recurrent, trained step by step. No fast-weight memory, no control that separates the error from the label. |
| Clark et al., [Meta-Learning Fast Weight Language Models](https://arxiv.org/abs/2212.02475) (2022) | Fast Weight Layers express dynamic evaluation as linear attention over the output-loss gradients of earlier tokens. The closest modern precedent. | Theirs is a dedicated layer placed on top of the transformer after its last attention layer. Here the error is an input to the body, read mid-depth and consumed by the model's ordinary layers above, which decide what to store. |
| Behrouz et al., [Titans](https://arxiv.org/abs/2501.00663) (2025) | A neural memory that writes in proportion to surprise, defined as the gradient of the memory's own associative loss. | That surprise is about the memory's reconstruction. Here it is about the language model's next-token prediction, which is what tells stored knowledge apart from new information. |
| Fan et al., [Feedback Transformer](https://arxiv.org/abs/2002.09402) (2020) | Lets lower layers attend to higher-layer representations of earlier positions. | Feeds representations, not errors, and gives up parallel training. |
| [Mixture of Inputs](https://arxiv.org/abs/2505.14827) (2025) | Training-free: mixes the output distribution into the next input embedding during generation. | Feeds the prediction, not its error against what arrived, and only at generation. |
| Fountas et al., [EM-LLM](https://arxiv.org/abs/2407.09450) (2024) | Uses model surprise at inference to segment context into episodic events for retrieval. | Surprise steers an external retrieval structure, not the model's own layers, and nothing is trained with it. |
| Belrose et al., [Tuned Lens](https://arxiv.org/abs/2303.08112) (2023) | Affine probes that decode next-token predictions from intermediate layers. | The readout here is such a probe, used as a component instead of an instrument. |
| Krause et al., [Dynamic Evaluation](https://arxiv.org/abs/1709.07432) (2017), Rannen-Triki et al., [Revisiting Dynamic Evaluation](https://arxiv.org/abs/2403.01518) (2024) | Gradient steps on the weights at test time. | The same signal family, applied by an optimizer to the weights instead of being read by the model. |
| Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024) | The delta-rule memory this repository ports. | The substrate, unchanged. |

## What I believe is new

1. **The mechanism in this form.** The closed-form error of a mid-depth next-token readout, fed to the layers above at the token's own position, in a causal language model trained in one parallel pass. I found the error-as-input idea in recurrent networks and output gradients in a top-of-stack fast-weight layer, but not this combination.
2. **The question.** Whether prediction error lets a learned fast-weight memory divide labor with the slow weights, measured as recall of context that contradicts them under memory load.
3. **The test.** A label-only control with the same module, parameters and readout loss, plus a design in which a model with the feedback withheld trains exactly like the baseline, so differences between arms come from what is injected and nothing else.

Not new, and not claimed: prediction-error feedback as an idea, surprise-gated memories, output-gradient fast weights, intermediate readouts.

**Uncertainty about novelty.** The search covered the papers above and their neighbors and was not exhaustive, least of all for 2026. A paper that feeds an intermediate readout's error upward in a parallel-trained language model may exist. If it does, contributions 2 and 3 may still stand.

## The experiment

**Task: override recall.** Synthetic, drawn on demand, nothing downloaded. A sequence is key-value pairs, one token each. A fixed rule gives every one of 512 keys a value, which training stores in the weights. Each sequence also picks 16 keys as exceptions with other values, which only the sequence can teach. 30% of pairs are drawn from the exceptions. A pair is one of three kinds:

- `rule`: predictable from the weights.
- `first_exception`: unpredictable. Accuracy above chance here means a leak.
- `repeat_exception`: predictable only by recalling the exception from context. **This is where the hypothesis lives.**

**Arms.** All arms of a seed start from the same weights and read the same sequences in the same order.

| Arm | Model |
|---|---|
| `baseline` | the repository's model, unchanged |
| `error` | surprise feedback before layer 5 of 8 |
| `label` | the control: the same module with the same parameters, readout and readout loss, but it injects only the arriving token's output embedding. No prediction, no surprisal. |

The label arm is the strongest alternative explanation made concrete: that any gain comes from the extra parameters, the extra compute, the auxiliary loss, or a second channel for token identity, and not from the error.

**Stacks.** `linear` makes all 8 layers Gated DeltaNet, so a fixed-size memory is the only path back and the hypothesis is cleanest. `hybrid` is `configs/tiny.json`'s own pattern with sparse attention, which can recall exact matches without memory pressure and so shows whether the effect survives next to attention.

**Load.** At the trained length (256 pairs) a sequence holds about 160 distinct keys, and about 390 at the long evaluation (1024 pairs), against 16 exceptions at either length. A DeltaNet layer here has 4 key heads of 64 dimensions. Storing everything gets harder with length. Storing surprises does not.

**Primary metric.** Loss in nats on `repeat_exception` pairs, linear stack, trained length, as the difference `error - label` paired by seed.

### Falsifiable prediction

On the linear stack, `error - label` is below zero on every seed at the trained length, is larger in magnitude on the long evaluation, and withholding the feedback from the trained error arm raises its loss.

| Outcome | Reading |
|---|---|
| `error - label` below zero on every seed, larger on the long evaluation, and the error arm degrades when its feedback is withheld | **Supports.** Worth a larger study. |
| `error - label` within the spread across seeds while both beat `baseline` | **Weakens.** An extra input helps. The error in it does not. |
| `error - label` at or above zero on both evaluations, with the checks below passing | **Rules out** the hypothesis at this scale. |
| Every arm's repeat accuracy near 0 or near 1, or the readout's rule accuracy low | **Uninformative.** The task is too hard, too easy, or the readout cannot predict the rule, in which case the error arm's signal is the label arm's under another name. Change the load or the budget and rerun. |
| First-exception accuracy well above chance in any arm | **Bug.** Nothing before an exception's first appearance says what its value is. |

With three seeds this is a screen. Read the per-seed signs, not a p-value.

### What is controlled

| Concern | How it is handled |
|---|---|
| Data exposure | Training sequences come from a generator seeded by the run's seed, identical across arms. Evaluation sequences come from a separate fixed seed and are identical across all runs. Every sequence is new, so no evaluation exception can be memorized. |
| Randomness | Three seeds, paired differences, per-seed sign counts. The module draws no random numbers and injects zero at the start, so arms share their initial weights and compute the same function at step 0. |
| Parameters | Both feedback arms add the same 8d² + 8d parameters (526,336 at d = 256). The baseline has none, which is why the claim rests on `error - label`. Counts are recorded per run. |
| Compute | The task's vocabulary is 1,032 tokens, so the readout's vocabulary passes are small and the two feedback arms are near matched. Tokens per second and minutes per run are recorded per arm. |
| Optimization side effects | The readout reads detached streams and a detached output embedding, and its parameters are clipped separately. Its loss cannot move the body, the output head, or the body's clipping. |

### Run it

From the repository root:

```
uv run experiment
```

That trains 18 runs (2 stacks x 3 seeds x 3 arms). Each run is 1000 steps of 16 sequences of 512 tokens, about 8.2M training tokens. It writes `results/<timestamp>-surprise-feedback/`:

- `summary.md`: the tables and the decision rule above, rewritten after every run, so stopping early with Ctrl-C keeps what finished
- `experiment_config.json`: every setting
- `measurements.jsonl`: one line per run with all evaluations, checkpoints, parameter counts and throughput
- `runs/<stack>-<arm>-seed<n>/`: the exact `model_config.json` and per-step `steps.jsonl`

I have not measured the run time. The command prints an estimate of the time remaining after the first run finishes. Every setting is a flag (`uv run experiment --help`). Useful smaller forms:

```
uv run experiment --stacks linear          # the 9 runs the primary metric needs
uv run experiment --slug plumbing --stacks linear --seeds 0 --step-count 20 --warmup-step-count 5 --dense-attention-step-count 0 --evaluate-every 10
```

The second is a plumbing check, not a result: three 20-step runs that exercise training, every evaluation and the summary before you commit to the full run. `--dense-attention-step-count` must stay below `--step-count`.

### Tests

Written and left unrun, as requested. They run on the CPU.

```
uv run pytest tests/test_surprise_feedback.py tests/test_override_recall.py tests/test_experiment.py tests/test_entry_points.py -v
uv run poe devops     # lint, types and the whole suite, including the existing baseline tests
```

- `tests/test_surprise_feedback.py`: the mechanism and the baseline. The error equals autograd's gradient of the readout's log-likelihood. An expected token sends nearly nothing. Feedback about a token lands on that token and never earlier. Cached decoding equals the whole-sequence pass. A model without the config key has no new tensors and unchanged outputs. A model with it starts with the same weights and function. With its feedback withheld it trains like the baseline.
- `tests/test_override_recall.py`: the task. Layout, rule and exception values, pair kinds, determinism.
- `tests/test_experiment.py`: the wiring. Arms differ only in the feedback, evaluation scores each kind at the right position, a micro experiment writes all its files, arms start from the same loss, the summary's paired differences, and the command's flags.

## Code walkthrough

Read in this order. Imports still only point down (`app > api > {training, inference, data} > model > types`).

| File | What to look at |
|---|---|
| `qwentorch/model/surprise_feedback.py` | The whole mechanism, about 100 lines. `forward` is the readout, the two signals, and the one-position shift. |
| `qwentorch/types/model_config.py` | `SurpriseFeedbackConfigType` and the optional `surprise_feedback` key. Absent, the model is the baseline. The drafting head never gets it. |
| `qwentorch/model/text_model.py` | Five lines in `forward`: call the module before its layer and add the result to the streams. |
| `qwentorch/model/multimodal_model.py`, `conditional_generation.py`, `decoding_cache.py` | Plumbing: the output embedding goes down, the readout logits come up through the new `forward_with_readout`, and the cache carries the last prediction so token-by-token generation matches. `forward` and `forward_with_drafts` keep their signatures. |
| `qwentorch/training/losses.py`, `loop.py`, `qwentorch/types/run.py` | `readout_loss`, added to the objective when a readout exists, with the readout's parameters clipped apart. Steps record `readout_loss`. |
| `qwentorch/types/experiment.py`, `qwentorch/data/override_recall.py` | The task and the experiment's settings and measurements. |
| `qwentorch/api/experiment.py` | Derives each run's model config, trains with the existing `train` loop, evaluates per pair kind, with and without the feedback. |
| `qwentorch/data/experiment_store.py`, `qwentorch/app/experiment.py` | Files and `summary.md`, and the `uv run experiment` command. |

## Observations

None. No model, training, test or experiment has been run. The numbers in this document are settings or arithmetic, not measurements.

## Known limits of this first experiment

- **The baseline can in principle do this itself.** A model can carry its prediction forward one position and compare it with what arrives. The experiment asks whether handing over the error helps under a fixed budget. A null result is plausible and would be informative.
- **The readout is a detached linear probe.** If the lower half does not make the rule linearly readable, the error arm degenerates toward the label arm. The summary reports the readout's rule accuracy for this reason. Training the lower half through the readout (deep supervision) is a deliberate omission, since it would change the body and break the exact pairing.
- **The task favors the hypothesis.** It separates what the weights know from what the context adds as sharply as possible. A positive result justifies natural text next, not a general claim.
- **One alternative is not separated.** The error contains the prediction made at the previous position, so it is also a one-position shifted connection. An arm that injects the prediction alone would separate "error" from "prediction", and one that injects the surprisal scalar alone would show how much the direction adds. Neither is in this run.
- **Keys are unpredictable by construction,** so at key positions the error arm's signal is close to the label arm's. The informative difference is at value positions.
- **The long evaluation is beyond the trained length for every arm.** It compares arms under equal extrapolation. It is cleanest on the linear stack, which has no position encoding to extrapolate.
- **Defaults are reasoned, not tuned.** Steps, learning rate, exception count and rate may put the task at floor or ceiling. The summary says so when that happens.
- **Cost at a real vocabulary.** With 248,320 tokens the readout adds roughly two to three vocabulary-sized passes per training step. A top-k approximation of the expectation is the obvious engineering follow-up and is not built.
- **Text only.** At image positions the module would use the image placeholder token's embedding. The experiment has no images.

## Handoff

**Where to start:** `qwentorch/model/surprise_feedback.py`, then `git diff` for the modified files, then the new files in the walkthrough order. Everything is unstaged and uncommitted.

**Checked (static only):**

- `ruff check .`, `ruff format --check .` and `ty check` pass over the package and the tests.
- Each new test was read against the code it exercises: signatures, shapes, file names, summary strings and the arithmetic of its expected values.

**Not verified:**

- No test has been run, new or existing. Thresholds on training behavior over a dozen steps are the likeliest to need adjusting.
- No forward pass, training step or experiment has been executed, on CPU or MPS. Run time and memory on the M4 Max are unmeasured.
- Whether the task is learnable within the default budget, and whether the readout reaches high rule accuracy.
- That no prior paper covers the mechanism.

**Suggested first move:** run the plumbing command above, then the four test files, then `uv run experiment --stacks linear`.
