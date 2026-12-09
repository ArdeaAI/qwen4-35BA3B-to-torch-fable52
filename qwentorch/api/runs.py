"""Use-case: list and inspect past runs."""

from qwentorch.data.run_store import stored_runs
from qwentorch.types.run import StoredRunType
from qwentorch.types.training_config import TrainingStageType


def find_run(name: str | None = None, stage: TrainingStageType | None = None) -> StoredRunType:
    """Looks up a run that left a snapshot.

    Args:
        name: The run's directory name under `models/`. Omitted, the latest run.
        stage: With no name, the latest run of this stage.

    Raises:
        ValueError: No run has that name, or no such run exists yet.
    """
    runs = {run.name: run for run in stored_runs()}
    if name is not None and runs:
        if name not in runs:
            raise ValueError(f"no run is named {name!r}: there is {', '.join(runs)}")
        return runs[name]
    of_stage = [run for run in runs.values() if stage in (None, run.training_config.stage)]
    if not of_stage:
        raise ValueError(f"no {f'{stage} run' if stage else 'run'} has left a snapshot under models/: train one with `uv run train`")
    return of_stage[-1]
