from datetime import datetime
from pathlib import Path

import pytest
import torch
from torch import nn

from qwentorch.data.run_store import RunStore, load_snapshot, load_training_config, stored_runs
from qwentorch.types.run import RunIdentityType, StoredRunType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType

RUN = RunIdentityType(started_at=datetime(2026, 12, 9, 14, 5, 7), slug="first-run")


def test_run_name_is_the_start_time_then_the_slug() -> None:
    assert RUN.name == "20261209_140507-first-run"


@pytest.mark.parametrize("slug", ["", "First", "two words", "-edge", "under_score", "a/b"])
def test_invalid_slug_is_rejected(slug: str) -> None:
    with pytest.raises(ValueError):
        RunIdentityType(started_at=datetime.now(), slug=slug)


def test_store_names_its_directories_after_the_run_and_reads_back_its_steps(tmp_path: Path) -> None:
    measured = {"next_token_loss": 5.0, "load_balancing_loss": 8.1, "indexer_loss": 0.3, "learning_rate": 1e-3, "tokens_per_second": 5000.0, "image_count": 0}
    steps = [TrainingStepType(step=1, attention_is_dense=True, **measured), TrainingStepType(step=2, attention_is_dense=False, validation_loss=4.5, draft_loss=6.2, **measured)]

    store = RunStore(RUN, tmp_path / "models", tmp_path / "results")
    for step in steps:
        store.record(step)

    assert (store.snapshots_directory, store.results_directory) == (tmp_path / "models" / RUN.name, tmp_path / "results" / RUN.name)
    assert store.steps() == steps
    with pytest.raises(FileExistsError):
        RunStore(RUN, tmp_path / "models", tmp_path / "results")


def test_stored_runs_are_those_with_snapshots_and_settings_earliest_first(tmp_path: Path) -> None:
    models, results = tmp_path / "models", tmp_path / "results"
    snapshots_of_run = {(9, "second"): ["step-0000010.pt", "step-0000002.pt"], (8, "first"): ["step-0000001.pt"], (10, "never-saved"): []}
    for (day, slug), snapshot_names in snapshots_of_run.items():
        store = RunStore(RunIdentityType(started_at=datetime(2026, 12, day, 12), slug=slug), models, results)
        store.save_configs("{}", TrainingConfigType(slug=slug))
        for snapshot_name in snapshot_names:
            (store.snapshots_directory / snapshot_name).touch()
    (models / "20261211_120000-settings-lost").mkdir()
    (models / "20261211_120000-settings-lost/step-0000001.pt").touch()

    first, second = stored_runs(models, results)

    assert first.name == "20261208_120000-first"
    assert second == StoredRunType(
        name="20261209_120000-second",
        model_config_path=models / "20261209_120000-second/config.json",
        snapshot_paths=(models / "20261209_120000-second/step-0000002.pt", models / "20261209_120000-second/step-0000010.pt"),
        results_directory=results / "20261209_120000-second",
        training_config=TrainingConfigType(slug="second"),
    )
    assert stored_runs(tmp_path / "missing", results) == []


def test_training_config_reads_back_as_saved(tmp_path: Path) -> None:
    config = TrainingConfigType(stage="posttrain", starting_run="20261208_120000-first", slug="other", model_config_path=Path("configs/other.json"), learning_rate=1e-4)
    store = RunStore(RUN, tmp_path / "models", tmp_path / "results")

    store.save_configs("{}", config)

    assert load_training_config(store.results_directory) == config


def test_a_snapshot_loads_into_the_model_it_was_saved_from_and_no_other(tmp_path: Path) -> None:
    store = RunStore(RUN, tmp_path / "models", tmp_path / "results")
    saved, same_model, grown_model = nn.Linear(2, 3), nn.Linear(2, 3), nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    path = store.save_snapshot(saved, step=1)

    load_snapshot(same_model, path)

    assert torch.equal(same_model.weight, saved.weight)
    # Such as a snapshot saved before the model was given a part.
    with pytest.raises(ValueError, match=r"step-0000001.pt does not fit the model. Tensors that differ: 6, the first 0.bias"):
        load_snapshot(grown_model, path)
