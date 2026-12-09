"""Use-case: list and inspect past runs."""

from qwentorch.data.run_store import stored_runs
from qwentorch.types.run import StoredRunType


def find_run(name: str | None = None) -> StoredRunType:
    """Looks up a run that left a snapshot.

    Args:
        name: The run's directory name under `models/`. Omitted, the latest run.

    Raises:
        ValueError: No run has that name, or no run exists yet.
    """
    runs = {run.name: run for run in stored_runs()}
    if not runs:
        raise ValueError("no run has left a snapshot under models/: train one with `uv run train`")
    if name is None:
        return list(runs.values())[-1]
    if name not in runs:
        raise ValueError(f"no run is named {name!r}: there is {', '.join(runs)}")
    return runs[name]
