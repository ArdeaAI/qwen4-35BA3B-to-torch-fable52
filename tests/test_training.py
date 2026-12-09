import json
import re
from dataclasses import replace
from itertools import repeat
from pathlib import Path
from typing import Any

import pytest
import torch

from qwentorch.api import training
from qwentorch.api.training import start_training
from qwentorch.data.tokenizer import Tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.sparse_attention import Indexer
from qwentorch.training.loop import train
from qwentorch.types.batch import IGNORED_LABEL, BatchType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.training_config import TrainingConfigType


def one_batch(micro_config: Qwen4ConfigType) -> BatchType:
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (2, 48))
    return BatchType(token_ids=token_ids, labels=token_ids, images=[])


def test_loss_falls_and_attention_turns_sparse(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    config = TrainingConfigType(step_count=12, warmup_step_count=2, learning_rate=1e-2, dense_attention_step_count=4, validate_every=5)

    steps = list(train(model, micro_config.text_config, repeat(batch), [batch], config, torch.device("cpu")))

    assert [step.step for step in steps] == list(range(1, 13))
    # Memorizing one small batch.
    assert steps[-1].next_token_loss < 0.85 * steps[0].next_token_loss
    assert [step.attention_is_dense for step in steps] == [True] * 4 + [False] * 8
    assert not any(module.selects_every_block for module in model.modules() if isinstance(module, Indexer))
    assert [step.step for step in steps if step.validation_loss is not None] == [5, 10, 12]
    assert [steps[index].learning_rate for index in (0, 1, -1)] == pytest.approx([0.005, 0.01, 0.001])


def test_drafting_trains_the_head_and_its_loss_falls(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    head_as_built = [parameter.clone() for parameter in model.mtp.parameters()]
    config = TrainingConfigType(step_count=12, warmup_step_count=2, learning_rate=1e-2, draft_step_count=2)

    steps = train(model, micro_config.text_config, repeat(batch), [batch], config, torch.device("cpu"))
    draft_losses = [draft_loss for step in steps if (draft_loss := step.draft_loss) is not None]

    assert len(draft_losses) == 12 and draft_losses[-1] < 0.9 * draft_losses[0]
    assert not any(torch.equal(as_built, trained) for as_built, trained in zip(head_as_built, model.mtp.parameters()))


def test_without_drafting_the_head_stays_as_built(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    head_as_built = [parameter.clone() for parameter in model.mtp.parameters()]
    config = TrainingConfigType(step_count=3, warmup_step_count=1, learning_rate=1e-2, draft_step_count=0)

    steps = list(train(model, micro_config.text_config, repeat(batch), [batch], config, torch.device("cpu")))

    assert [step.draft_loss for step in steps] == [None] * 3
    assert all(torch.equal(as_built, trained) for as_built, trained in zip(head_as_built, model.mtp.parameters()))


def test_gradient_clipping_bounds_each_update(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    # Adam rescales any gradient it can tell from zero. Clipped far below its epsilon, the gradient no longer moves the weights.
    config = TrainingConfigType(step_count=3, warmup_step_count=1, learning_rate=1e-2, weight_decay=0.0, gradient_clip_norm=1e-12)

    steps = list(train(model, micro_config.text_config, repeat(batch), [batch], config, torch.device("cpu")))

    assert steps[-1].next_token_loss == pytest.approx(steps[0].next_token_loss, abs=1e-4)


def test_a_non_finite_loss_stops_training(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    config = TrainingConfigType(step_count=5, warmup_step_count=1, learning_rate=float("inf"))

    with pytest.raises(FloatingPointError, match="step 2"):
        list(train(model, micro_config.text_config, repeat(batch), [batch], config, torch.device("cpu")))


def test_a_run_leaves_named_directories_with_snapshots_measurements_and_a_figure(run_config: TrainingConfigType, micro_config: Qwen4ConfigType) -> None:
    run, steps = start_training(run_config)
    steps = list(steps)

    assert re.fullmatch(r"\d{8}_\d{6}-test-run", run.identity.name)
    assert (run.snapshots_directory, run.results_directory) == (Path("models") / run.identity.name, Path("results") / run.identity.name)
    assert sorted(path.name for path in run.snapshots_directory.iterdir()) == ["config.json", "step-0000002.pt", "step-0000004.pt"]
    assert sorted(path.name for path in run.results_directory.iterdir()) == ["steps.jsonl", "training.png", "training_config.json"]
    assert [step.image_count for step in steps] == [0, 4, 0, 4]
    assert [step.validation_loss is not None for step in steps] == [False, True, False, True]
    assert [json.loads(line)["step"] for line in (run.results_directory / "steps.jsonl").read_text().splitlines()] == [1, 2, 3, 4]
    assert json.loads((run.results_directory / "training_config.json").read_text())["slug"] == "test-run"
    assert (run.results_directory / "training.png").read_bytes().startswith(b"\x89PNG")
    # The snapshot and the config saved beside it rebuild the model.
    assert Qwen4ConfigType.from_json((run.snapshots_directory / "config.json").read_text()) == micro_config
    ConditionalGenerationModel(micro_config).load_state_dict(torch.load(run.snapshots_directory / "step-0000004.pt", weights_only=True))


def test_a_run_cut_short_still_leaves_its_weights_and_figure(run_config: TrainingConfigType) -> None:
    run, steps = start_training(run_config)
    next(steps)
    steps.close()

    assert sorted(path.name for path in run.snapshots_directory.iterdir()) == ["config.json", "step-0000001.pt"]
    assert (run.results_directory / "training.png").exists()


def test_a_bad_slug_fails_before_anything_is_written(run_config: TrainingConfigType) -> None:
    with pytest.raises(ValueError, match="slug"):
        start_training(TrainingConfigType(slug="Not A Slug"))

    assert not Path("results").exists()


def test_too_little_data_fails_before_anything_is_written(run_config: TrainingConfigType) -> None:
    with pytest.raises(ValueError, match="a batch needs 10000"):
        start_training(replace(run_config, batch_size=10_000))

    assert not Path("results").exists()


def test_post_training_starts_from_a_pre_trained_runs_weights_and_reads_conversations(
    run_config: TrainingConfigType, tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    pretrained, steps = start_training(run_config)
    list(steps)
    # A post-trained run, named to sort last even when both start within one second: the default must pass over it.
    post_training = replace(run_config, stage="posttrain", slug="zz-chat", sequence_length=64)
    post_trained, steps = start_training(post_training)
    list(steps)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(training, "train", lambda model, text_config, batches, validation_batches, config, device: calls.append(locals()) or iter(()))

    run, _ = start_training(replace(post_training, slug="zz-chat-again"))
    chained_run, _ = start_training(replace(post_training, slug="zz-chat-chained", starting_run=post_trained.identity.name))

    call, _ = calls
    snapshot = torch.load(pretrained.snapshots_directory / "step-0000004.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(tensor.cpu(), snapshot[name]) for name, tensor in call["model"].state_dict().items())
    # One pass over the requests, a batch of questions after each batch of them.
    requests, questions, *later_batches = (next(call["batches"]) for _ in range(58))
    for row, labels in zip(requests.token_ids, requests.labels):
        layout = (
            r"<\|im_start\|>system\nReasoning effort is set to off.<\|im_end\|>\n<\|im_start\|>user\nContinue this story: Story \d+: once there was a tiny model.<\|im_end\|>\n"
        )
        assert re.match(layout, tokenizer.decode(row.tolist()))
        assert tokenizer.decode(labels[labels != IGNORED_LABEL].tolist()) == "It read and read.<|im_end|>"
    assert (len(requests.images), len(questions.images)) == (0, 4)
    assert all(tokenizer.decode(labels[labels != IGNORED_LABEL].tolist()).endswith("<|im_end|>") for labels in questions.labels)
    # The last two of the sixty requests are held out, and never trained on.
    trained_on = "".join(tokenizer.decode(row.tolist()) for batch in (requests, *later_batches[::2]) for row in batch.token_ids)
    held_out = "".join(tokenizer.decode(row.tolist()) for batch in call["validation_batches"] for row in batch.token_ids)
    assert sorted(int(number) for number in re.findall(r"Story (\d+):", trained_on)) == list(range(58))
    assert sorted(int(number) for number in re.findall(r"Story (\d+):", held_out)) == [58, 59]
    saved, chained = (json.loads((started.results_directory / "training_config.json").read_text()) for started in (run, chained_run))
    assert (saved["stage"], saved["starting_run"], saved["model_config_path"]) == ("posttrain", pretrained.identity.name, str(pretrained.snapshots_directory / "config.json"))
    assert chained["starting_run"] == post_trained.identity.name


def test_post_training_needs_a_run_to_start_from(run_config: TrainingConfigType) -> None:
    with pytest.raises(ValueError, match="no pretrain run has left a snapshot"):
        start_training(replace(run_config, stage="posttrain"))

    assert not Path("results").exists()
