import json
import re
import shutil
from collections.abc import Iterator
from itertools import repeat
from pathlib import Path

import pytest
import torch

from qwentorch.api.training import start_training
from qwentorch.data import datasets
from qwentorch.data.tokenizer import Tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.sparse_attention import Indexer
from qwentorch.training.loop import train
from qwentorch.types.batch import BatchType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.training_config import TrainingConfigType
from tests.oracle import CONFIGS_DIRECTORY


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


@pytest.fixture
def run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokenizer: Tokenizer, micro_config_json: str) -> Iterator[TrainingConfigType]:
    """A four-step run of the micro model in an empty working directory: the tokenizer is linked in and the stories' download is faked."""

    def fake_download(url: str, destination: Path, byte_limit: int) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(f"Story {number}: once there was a tiny model that read and read.\n<|endoftext|>\n" for number in range(60)) + "Once up")
        return destination

    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/tokenizer").symlink_to(CONFIGS_DIRECTORY.parent / "datasets/tokenizer")
    (tmp_path / "micro.json").write_text(micro_config_json)
    monkeypatch.setattr(datasets, "download", fake_download)
    monkeypatch.chdir(tmp_path)
    counts = {"step_count": 4, "batch_size": 2, "sequence_length": 32, "caption_batch_every": 2, "caption_batch_size": 4, "warmup_step_count": 1, "dense_attention_step_count": 2}
    counts |= {"validate_every": 2, "validation_batch_count": 1, "snapshot_every": 2, "tiny_stories_megabytes": 1, "shapes_image_count": 8}
    yield TrainingConfigType(slug="test-run", model_config_path=tmp_path / "micro.json", **counts)
    # Snapshots are large: they do not outlive the test.
    shutil.rmtree(tmp_path / "models", ignore_errors=True)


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
