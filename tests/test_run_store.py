from datetime import datetime
from pathlib import Path

import pytest

from qwentorch.data.run_store import RunStore
from qwentorch.types.run import RunIdentityType, TrainingStepType

RUN = RunIdentityType(started_at=datetime(2026, 12, 9, 14, 5, 7), slug="first-run")


def test_run_name_is_the_start_time_then_the_slug() -> None:
    assert RUN.name == "20261209_140507-first-run"


@pytest.mark.parametrize("slug", ["", "First", "two words", "-edge", "under_score", "a/b"])
def test_invalid_slug_is_rejected(slug: str) -> None:
    with pytest.raises(ValueError):
        RunIdentityType(started_at=datetime.now(), slug=slug)


def test_store_names_its_directories_after_the_run_and_reads_back_its_steps(tmp_path: Path) -> None:
    measured = {"next_token_loss": 5.0, "load_balancing_loss": 8.1, "indexer_loss": 0.3, "learning_rate": 1e-3, "tokens_per_second": 5000.0, "image_count": 0}
    steps = [TrainingStepType(step=1, attention_is_dense=True, **measured), TrainingStepType(step=2, attention_is_dense=False, validation_loss=4.5, **measured)]

    store = RunStore(RUN, tmp_path / "models", tmp_path / "results")
    for step in steps:
        store.record(step)

    assert (store.snapshots_directory, store.results_directory) == (tmp_path / "models" / RUN.name, tmp_path / "results" / RUN.name)
    assert store.steps() == steps
    with pytest.raises(FileExistsError):
        RunStore(RUN, tmp_path / "models", tmp_path / "results")
