import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from qwentorch.app import train
from qwentorch.types.run import RunIdentityType, TrainingRunType
from qwentorch.types.training_config import TrainingConfigType


@pytest.fixture
def received(monkeypatch: pytest.MonkeyPatch) -> list[TrainingConfigType]:
    """The configs the app starts training with, in place of training."""
    received = []

    def fake_start_training(config: TrainingConfigType) -> tuple[TrainingRunType, object]:
        received.append(config)
        identity = RunIdentityType(started_at=datetime.now(), slug=config.slug)
        return TrainingRunType(identity=identity, device="cpu", parameter_count=1, snapshots_directory=Path("models"), results_directory=Path("results")), (step for step in ())

    monkeypatch.setattr(train, "start_training", fake_start_training)
    return received


def test_flags_become_a_typed_training_config(received: list[TrainingConfigType], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--slug", "my-run", "--step-count", "7", "--learning-rate", "0.01", "--model-config-path", "configs/other.json"])

    train.main()

    assert received == [TrainingConfigType(slug="my-run", step_count=7, learning_rate=0.01, model_config_path=Path("configs/other.json"))]


def test_the_stage_sets_the_defaults_that_flags_override(received: list[TrainingConfigType], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--step-count", "7", "--stage", "posttrain", "--starting-run", "20261209_120000-pretrain"])

    train.main()

    assert received == [replace(TrainingConfigType.for_stage("posttrain"), step_count=7, starting_run="20261209_120000-pretrain")]


def test_an_invalid_setting_exits_with_a_usage_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--step-count", "0"])

    with pytest.raises(SystemExit) as exit_info:
        train.main()

    assert exit_info.value.code == 2
    assert "step_count must be at least 1" in capsys.readouterr().err
