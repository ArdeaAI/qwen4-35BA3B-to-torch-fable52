from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from qwentorch.api.runs import find_run, list_runs, run_steps
from qwentorch.data.run_store import RunStore
from qwentorch.types.run import RunIdentityType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType, TrainingStageType


def store_run(day: int, slug: str, stage: TrainingStageType = "pretrain") -> RunStore:
    store = RunStore(RunIdentityType(started_at=datetime(2026, 12, day, 12), slug=slug))
    store.save_configs("{}", TrainingConfigType(stage=stage, slug=slug))
    (store.snapshots_directory / "step-0000001.pt").touch()
    return store


def test_runs_are_listed_earliest_first_each_with_the_steps_it_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    measured = TrainingStepType(
        step=1, next_token_loss=5.0, load_balancing_loss=8.1, indexer_loss=0.3, learning_rate=1e-3, tokens_per_second=5e3, image_count=0, attention_is_dense=True
    )
    steps = [measured, replace(measured, step=2)]
    second, first = store_run(9, "second"), store_run(8, "first")
    for step in steps:
        second.record(step)
    first.record(steps[0])

    assert [(run.name, run_steps(run)) for run in list_runs()] == [("20261208_120000-first", steps[:1]), ("20261209_120000-second", steps)]


def test_find_run_defaults_to_the_latest_and_knows_runs_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="no run has left a snapshot"):
        find_run()
    store_run(9, "second")
    store_run(8, "first")

    assert find_run().name == "20261209_120000-second"
    assert find_run("20261208_120000-first").name == "20261208_120000-first"
    with pytest.raises(ValueError, match="no run is named 'third': there is 20261208_120000-first, 20261209_120000-second"):
        find_run("third")


def test_find_run_can_keep_to_one_stage_unless_a_run_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_run(9, "chat", "posttrain")
    with pytest.raises(ValueError, match="no pretrain run has left a snapshot"):
        find_run(stage="pretrain")
    store_run(8, "base")

    assert find_run().name == "20261209_120000-chat"
    assert find_run(stage="pretrain").name == "20261208_120000-base"
    assert find_run("20261209_120000-chat", stage="pretrain").name == "20261209_120000-chat"
